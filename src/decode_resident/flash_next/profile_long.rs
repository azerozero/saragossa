//! Operator-only measurements on real long-context Qwen4 state.
//! Run each ignored test alone with `--nocapture --test-threads=1`.

use std::time::Instant;

use metal::{Buffer, CommandBufferRef, Device, MTLResourceOptions, MTLSize, NSRange};

use super::attention::{IndexerDims, IndexerScratch, IndexerState, QsaDecodeDims, QsaScratch};
use super::index_topk::{encode_topk, DecodeTopk};
use super::session::{FlashNextSession, VERIFY_ROWS};
use super::set_value;
use super::tests::{diag_ids, DiagResult};
use crate::decode_resident::utils::{
    flash_sdpa_enabled, sdpa_2pass_blocks, sdpa_2pass_enabled, sdpa_2pass_min_len,
};
use crate::decode_resident::{DecodeResidentState, FullAttentionMetalState, KvFormat};
use crate::metal_backend::{
    command_buffer_gpu_ns, commit_and_wait, post_dispatch_barrier, EncoderEndGuard,
};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::test_support::local_dir;
use crate::{InferError, Result};

/// Test-only view: borrow real caches without exposing mutable session internals.
pub(super) struct QsaProfileParts<'a> {
    pub(super) arena: &'a DecodeResidentState,
    pub(super) layers: Vec<(&'a FullAttentionMetalState, &'a IndexerState)>,
    pub(super) scratch: &'a QsaScratch,
    pub(super) indexer: &'a IndexerScratch,
    pub(super) dims: QsaDecodeDims,
    pub(super) idx: IndexerDims,
}

fn min_median(samples: &mut [f64]) -> (f64, f64) {
    assert!(!samples.is_empty());
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    (
        samples[0],
        (samples[(samples.len() - 1) / 2] + samples[mid]) / 2.0,
    )
}

/// Command-buffer timestamps exclude CPU encoding, submission and wait overhead.
fn gpu_ms(command_buffer: &CommandBufferRef) -> Result<f64> {
    commit_and_wait(command_buffer)?;
    let ns = command_buffer_gpu_ns(command_buffer);
    if ns == 0 {
        return Err(InferError::Metal(
            "missing GPU command-buffer timestamps".into(),
        ));
    }
    Ok(ns as f64 / 1e6)
}

fn measure_gpu(
    warmup: usize,
    samples: usize,
    mut run: impl FnMut() -> Result<f64>,
) -> Result<(f64, f64)> {
    for _ in 0..warmup {
        run()?;
    }
    let mut times = (0..samples).map(|_| run()).collect::<Result<Vec<_>>>()?;
    Ok(min_median(&mut times))
}

#[test]
#[ignore = "profile: real weights, long prompt, idle GPU"]
fn profile_qwen4_decode_long_context() -> DiagResult {
    let dir = local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing Qwen4 model directory")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let capacity = ids.len().checked_add(80).ok_or("capacity overflow")?;
    let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    ckpt.config.mtp_layers = 0;
    let mut session = FlashNextSession::open(ckpt, capacity, Some(&crate::MemoryGuard::process()))?;
    let profiled = session.profiler_mut().is_some();
    println!(
        "LONG_CONTEXT prompt={} capacity={capacity} profile={profiled}",
        ids.len()
    );
    session.prefill(prefix)?;
    let mut next = session.greedy_step(last, false, false)?.argmax as usize;
    if profiled {
        println!("PROFILE_MODE per-brick only; T_step_ms, QSA_KERNEL and BW require profile=0");
        session.profiler_mut().ok_or("missing profiler")?.clear();
        for _ in 0..64 {
            next = session.greedy_step(next, false, false)?.argmax as usize;
        }
        let report = session.profiler_mut().ok_or("missing profiler")?.report();
        let gpu = report.sum_ms_per_step;
        report.print_header(
            format!(
                "PROFILE steps=64 gpu_ms_per_step={gpu:.3}{} dispatches_per_step={:.0}",
                report.sum_suffix(),
                report.dispatches_per_step,
            ),
            |line| println!("{line}"),
        );
        if let Some(span) = report.wall_ms_per_step {
            println!("  GPU step wall {span:.6} ms/step");
        }
        let stages = report.wall_ms_per_step.is_some();
        for row in report.rows {
            let percent = if gpu > 0.0 {
                100.0 * row.ms_per_step / gpu
            } else {
                0.0
            };
            println!("{}", row.step_line(stages, percent));
        }
    } else {
        println!("PROFILE_MODE unprofiled wall time and isolated GPU kernels");
        for _ in 0..4 {
            next = session.greedy_step(next, false, false)?.argmax as usize;
        }
        let started = Instant::now();
        for _ in 0..64 {
            next = session.greedy_step(next, false, false)?.argmax as usize;
        }
        println!(
            "T_step_ms {:.6}",
            started.elapsed().as_secs_f64() * 1e3 / 64.0
        );
        // The isolated kernels overwrite scratch; no decode reuses this session afterwards.
        profile_qsa_kernels(&session)?;
        let device = session.head_parts().0.device().to_owned();
        // Release the model before allocating the fresh 1 GiB bandwidth-probe pair.
        drop(session);
        profile_bandwidth(&device)?;
    }
    Ok(())
}

/// Ceiling only: stale selections are deliberately allowed to change the output.
#[test]
#[ignore = "ablation: real weights, long prompt, idle GPU, profiler disabled"]
fn ablate_qwen4_decode_topk() -> DiagResult {
    let dir = local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing Qwen4 model directory")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let capacity = ids.len().checked_add(300).ok_or("capacity overflow")?;
    let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    ckpt.config.mtp_layers = 0;
    assert!(
        ids.len() / ckpt.config.indexer_compress
            > ckpt.config.indexer_budget / ckpt.config.indexer_compress,
        "the prompt must reach sparse QSA"
    );
    let mut session = FlashNextSession::open(ckpt, capacity, Some(&crate::MemoryGuard::process()))?;
    assert!(
        session.profiler_mut().is_none(),
        "top-k ablation requires SARAGOSSA_FLASH_NEXT_PROFILE=0"
    );
    session.prefill(prefix)?;
    let mut next = session.greedy_step(last, false, false)?.argmax as usize;
    // Normal warm-up initializes the shared selection before any skipped top-k.
    for _ in 0..4 {
        next = session.greedy_step(next, false, false)?.argmax as usize;
    }

    const ARMS: [char; 8] = ['A', 'B', 'B', 'A', 'B', 'A', 'A', 'B'];
    const STEPS: usize = 32;
    let mut times = [0.0; ARMS.len()];
    for (block, arm) in ARMS.into_iter().enumerate() {
        session.skip_index_topk = arm == 'B';
        let started = Instant::now();
        for _ in 0..STEPS {
            // Each arm feeds back its own argmax, with no reference-token replay.
            // `step` waits for GPU completion before returning.
            next = session.greedy_step(next, false, false)?.argmax as usize;
        }
        let ms_per_step = started.elapsed().as_secs_f64() * 1e3 / STEPS as f64;
        times[block] = ms_per_step;
        println!("ABL block={block} arm={arm} ms_per_step={ms_per_step:.6}");
    }
    // Adjacent pairs are AB, BA, BA, AB; always report A/B before sorting.
    let pairs = ARMS
        .chunks_exact(2)
        .zip(times.chunks_exact(2))
        .map(|(arms, pair)| {
            let ratio = if arms[0] == 'A' {
                pair[0] / pair[1]
            } else {
                pair[1] / pair[0]
            };
            format!("{ratio:.6}")
        })
        .collect::<Vec<_>>()
        .join(",");
    let mut a = Vec::with_capacity(4);
    let mut b = Vec::with_capacity(4);
    for (arm, time) in ARMS.into_iter().zip(times) {
        if arm == 'A' {
            a.push(time);
        } else {
            b.push(time);
        }
    }
    let (_, median_a) = min_median(&mut a);
    let (_, median_b) = min_median(&mut b);
    println!(
        "ABL_SUMMARY median_A={median_a:.6} median_B={median_b:.6} delta_ms={:.6} ratio={:.6} pairs=[{pairs}]",
        median_a - median_b,
        median_a / median_b,
    );
    Ok(())
}

/// Capture the actual queries' scores before shared indexer scratch is reused
/// by the next layer. Recomputing ten layers with the last query would hide
/// threshold/tie distributions and would not measure the real decode workload.
#[test]
#[ignore = "profile: real weights, long prompt, idle GPU"]
fn profile_qwen4_decode_topk_variants() -> DiagResult {
    use crate::metal_backend::read_u32_buffer;

    let dir = local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing Qwen4 model directory")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let capacity = ids.len().checked_add(80).ok_or("capacity overflow")?;
    let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    ckpt.config.mtp_layers = 0;
    let mut session = FlashNextSession::open(ckpt, capacity, Some(&crate::MemoryGuard::process()))?;
    session.prefill(prefix)?;
    // layers=true enables the existing per-layer GPU score/selection captures
    // during the first real decode after prefill, before any scratch overwrite.
    let captured = session
        .greedy_step(last, false, true)?
        .qsa
        .ok_or("missing per-layer QSA captures")?;
    let captures: Vec<_> = captured
        .into_iter()
        .enumerate()
        .filter_map(|(layer, capture)| capture.map(|capture| (layer, capture)))
        .collect();
    let parts = session.qsa_profile_parts();
    let (executor, kernels, _, _) = session.head_parts();
    let complete = session.position() / parts.idx.compress;
    let keep = parts.idx.keep;
    assert!(complete > keep, "the prompt must reach sparse QSA");
    assert_eq!(captures.len(), 10, "expected the ten trunk QSA layers");
    assert!(captures
        .iter()
        .all(|(_, (_, scores))| scores.len() == complete));

    let scores: Vec<_> = captures
        .iter()
        .map(|(_, (_, scores))| {
            executor.device().new_buffer_with_data(
                scores.as_ptr().cast(),
                std::mem::size_of_val(scores.as_slice()) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        })
        .collect();
    let outputs: Vec<_> = captures
        .iter()
        .map(|_| {
            executor.device().new_buffer(
                (keep * std::mem::size_of::<u32>()) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        })
        .collect();
    let queue = executor.device().new_command_queue();
    let run = |variant| -> Result<f64> {
        let command_buffer = queue.new_command_buffer();
        let guard = EncoderEndGuard::new(command_buffer.new_compute_command_encoder());
        for (scores, selected) in scores.iter().zip(&outputs) {
            // Share the session's radix scratch across all ten layers, exactly
            // as production does. No allocations/copies enter this timed CB.
            encode_topk(
                kernels,
                guard.encoder(),
                scores,
                selected,
                &parts.indexer.topk,
                complete,
                keep,
                variant,
            )?;
        }
        guard.end();
        gpu_ms(command_buffer)
    };
    run(DecodeTopk::Oracle)?;
    let reference = outputs
        .iter()
        .map(|output| read_u32_buffer(output, keep))
        .collect::<Result<Vec<_>>>()?;
    let capture_identical = captures
        .iter()
        .zip(&reference)
        .all(|((_, (selected, _)), expected)| selected == expected);
    let identical = || -> Result<bool> {
        let mut exact = true;
        for (((layer, _), output), expected) in captures.iter().zip(&outputs).zip(&reference) {
            let got = read_u32_buffer(output, keep)?;
            if &got != expected {
                eprintln!("TOPK_MISMATCH layer={layer}");
                exact = false;
            }
        }
        Ok(exact)
    };
    // Check B against the oracle before timing and after the seven samples so
    // scratch reuse cannot pass on a single lucky first invocation.
    let mut checks = Vec::new();
    for (variant, label, dispatches) in [(DecodeTopk::Oracle, "oracle", 1), (DecodeTopk::B, "B", 8)]
    {
        run(variant)?;
        checks.push((variant, label, dispatches, identical()?));
    }
    println!(
        "TOPK_STATE visible={} complete={complete} keep={keep} layers={} scratch_bytes={} capture_identical={capture_identical} warmup=2 samples=7",
        session.position(),
        captures.len(),
        parts.indexer.topk.partials.length() + parts.indexer.topk.state.length(),
    );
    let mut all_identical = capture_identical;
    for (variant, label, dispatches, before) in checks {
        let (min_ms, med_ms) = measure_gpu(2, 7, || run(variant))?;
        let exact = identical()? && before;
        println!("TOPK {label} dispatches_per_layer={dispatches} min_ms={min_ms:.6} med_ms={med_ms:.6} identical={exact}");
        all_identical &= exact;
    }
    assert!(
        all_identical,
        "decode top-k differs from the original kernel"
    );
    profile_topk_stages(&session, &scores, &outputs, &reference)?;
    Ok(())
}

/// Differential timing keeps all eight B dispatches for every captured layer.
/// Only the selected stage gains four dispatches; no reset/copy is timed.
fn profile_topk_stages(
    session: &FlashNextSession,
    scores: &[Buffer],
    outputs: &[Buffer],
    reference: &[Vec<u32>],
) -> Result<()> {
    use metal::{BufferRef, ComputeCommandEncoderRef};

    use crate::metal_backend::{
        install_dispatch_barrier_scope, profile_dispatch, read_u32_buffer, write_u8_buffer,
    };

    const EXTRA_REPEATS: usize = 4;
    let parts = session.qsa_profile_parts();
    let (executor, kernels, _, _) = session.head_parts();
    let device = executor.device();
    let scratch = &parts.indexer.topk;
    let count = session.position() / parts.idx.compress;
    let keep = parts.idx.keep;
    let groups = count.div_ceil(1024);
    let layers = scores.len();
    assert_eq!(layers, 10);
    assert_eq!(outputs.len(), layers);
    assert_eq!(reference.len(), layers);
    // Keep shifts, group counts and widths identical to index_topk::encode_topk.
    let stages = [
        ("hist_21", &kernels.index_topk_decode_hist, 21, groups, 256),
        ("merge_21", &kernels.index_topk_decode_merge, 21, 1, 1024),
        ("hist_10", &kernels.index_topk_decode_hist, 10, groups, 256),
        ("merge_10", &kernels.index_topk_decode_merge, 10, 1, 1024),
        ("hist_0", &kernels.index_topk_decode_hist, 0, groups, 256),
        ("final_merge", &kernels.index_topk_decode_merge, 0, 1, 1024),
        ("count", &kernels.index_topk_decode_count, 0, groups, 256),
        ("write", &kernels.index_topk_decode_write, 0, groups, 1024),
    ];
    let dispatch = |encoder: &ComputeCommandEncoderRef, groups: usize, threads: u64| {
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(groups as u64, 1, 1),
            MTLSize::new(threads, 1, 1),
        );
        post_dispatch_barrier(encoder);
    };
    let encode_stage =
        |encoder: &ComputeCommandEncoderRef, layer: usize, stage: usize, state: &BufferRef| {
            let (_, pipeline, shift, groups, threads) = stages[stage];
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(&scores[layer]), 0);
            encoder.set_buffer(1, Some(&outputs[layer]), 0);
            encoder.set_buffer(2, Some(&scratch.partials), 0);
            encoder.set_buffer(3, Some(state), 0);
            set_value(
                encoder,
                4,
                &[
                    count as u32,
                    keep as u32,
                    count.div_ceil(1024) as u32,
                    shift,
                ],
            );
            dispatch(encoder, groups, threads);
        };
    let check_outputs = || -> Result<()> {
        for (layer, (output, expected)) in outputs.iter().zip(reference).enumerate() {
            assert_eq!(
                &read_u32_buffer(output, keep)?,
                expected,
                "stage profiling differs from the oracle at captured layer {layer}"
            );
        }
        Ok(())
    };
    let queue = device.new_command_queue();
    let _barriers = install_dispatch_barrier_scope();

    // Capture each merge's actual GPU result once, outside the measurements.
    // The first two snapshots seed the next merge; the third checks its result.
    let merge_states: Vec<[Buffer; 3]> = (0..layers)
        .map(|_| {
            std::array::from_fn(|_| device.new_buffer(8, MTLResourceOptions::StorageModeShared))
        })
        .collect();
    let command_buffer = queue.new_command_buffer();
    let guard = EncoderEndGuard::new(command_buffer.new_compute_command_encoder());
    let encoder = guard.encoder();
    for (layer, states) in merge_states.iter().enumerate() {
        for stage in 0..stages.len() {
            encode_stage(encoder, layer, stage, &scratch.state);
            if matches!(stage, 1 | 3 | 5) {
                encoder.set_compute_pipeline_state(&kernels.copy_u32);
                encoder.set_buffer(0, Some(&scratch.state), 0);
                encoder.set_buffer(1, Some(&states[stage / 2]), 0);
                set_value(encoder, 2, &[2_u32, 0]);
                dispatch(encoder, 1, 2);
            }
        }
    }
    guard.end();
    commit_and_wait(command_buffer)?;
    check_outputs()?;
    let merge_values = merge_states
        .iter()
        .map(|states| {
            states
                .iter()
                .map(|state| read_u32_buffer(state, 2))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let replay_states: Vec<[Buffer; EXTRA_REPEATS]> = (0..layers)
        .map(|_| {
            std::array::from_fn(|_| device.new_buffer(8, MTLResourceOptions::StorageModeShared))
        })
        .collect();

    // Histogram/count overwrite their outputs using unchanged scores/state;
    // write overwrites selected without reading it. Merge 21 ignores old state.
    // Merge 10/0 instead read AND update prefix/remaining: each extra invocation
    // gets its own 8-byte shared state, reset on the CPU before the timed CB.
    // The normal invocation still updates production scratch, which the next
    // stage rebinds. No restoration dispatch or preceding stage is repeated.
    let run = |repeat: Option<usize>| -> Result<f64> {
        let seed = match repeat {
            Some(3) => Some(0),
            Some(5) => Some(1),
            _ => None,
        };
        if let Some(seed) = seed {
            for (states, values) in replay_states.iter().zip(&merge_values) {
                for state in states {
                    // The preceding run has completed before these host writes.
                    write_u8_buffer(state, bytemuck::cast_slice(&values[seed]))?;
                }
            }
        }
        let command_buffer = queue.new_command_buffer();
        let guard = EncoderEndGuard::new(command_buffer.new_compute_command_encoder());
        for (layer, states) in replay_states.iter().enumerate() {
            for stage in 0..stages.len() {
                encode_stage(guard.encoder(), layer, stage, &scratch.state);
                if repeat == Some(stage) {
                    for state in states {
                        let state = if seed.is_some() {
                            state
                        } else {
                            &scratch.state
                        };
                        encode_stage(guard.encoder(), layer, stage, state);
                    }
                }
            }
        }
        guard.end();
        gpu_ms(command_buffer)
    };
    println!("TOPK_STAGE_SETUP layers={layers} extra_repeats={EXTRA_REPEATS} warmup=2 samples=7 statistic=min; merge_10/final_merge replay independent GPU-captured prefix/remaining states, CPU-reset before each timed CB");
    for (stage, (name, ..)) in stages.iter().enumerate() {
        // Refresh the plain minimum near each repeated minimum to limit drift.
        let (plain_ms, _) = measure_gpu(2, 7, || run(None))?;
        check_outputs()?;
        let (repeated_ms, _) = measure_gpu(2, 7, || run(Some(stage)))?;
        check_outputs()?;
        if matches!(stage, 3 | 5) {
            for (layer, (states, values)) in replay_states.iter().zip(&merge_values).enumerate() {
                for state in states {
                    assert_eq!(
                        read_u32_buffer(state, 2)?,
                        values[stage / 2],
                        "{name} replay changed prefix/remaining at captured layer {layer}"
                    );
                }
            }
        }
        // Preserve negative deltas if timing noise exceeds the stage cost.
        let us_per_layer = (repeated_ms - plain_ms) * 1e3 / (EXTRA_REPEATS * layers) as f64;
        println!("TOPK_STAGE {name} us_per_layer={us_per_layer:.6}");
    }

    // One 4-byte copy prevents an empty kernel from being optimized away.
    // Its tiny payload approximates dispatch+barrier latency: one encoder,
    // 10 x 8 one-thread dispatches, including the same final buffer barrier.
    let latency_src = device.new_buffer_with_data(
        1_u32.to_ne_bytes().as_ptr().cast(),
        4,
        MTLResourceOptions::StorageModeShared,
    );
    let latency_dst = device.new_buffer(4, MTLResourceOptions::StorageModeShared);
    let (latency_ms, _) = measure_gpu(2, 7, || {
        let command_buffer = queue.new_command_buffer();
        let guard = EncoderEndGuard::new(command_buffer.new_compute_command_encoder());
        let encoder = guard.encoder();
        encoder.set_compute_pipeline_state(&kernels.copy_u32);
        encoder.set_buffer(0, Some(&latency_src), 0);
        encoder.set_buffer(1, Some(&latency_dst), 0);
        set_value(encoder, 2, &[1_u32, 0]);
        for _ in 0..layers * stages.len() {
            dispatch(encoder, 1, 1);
        }
        guard.end();
        gpu_ms(command_buffer)
    })?;
    assert_eq!(read_u32_buffer(&latency_dst, 1)?, [1]);
    let us_per_dispatch = latency_ms * 1e3 / (layers * stages.len()) as f64;
    println!("TOPK_LATENCY us_per_dispatch={us_per_dispatch:.6}");
    Ok(())
}

#[derive(Clone, Copy)]
enum QsaKernel {
    IndexScores,
    IndexTopk(DecodeTopk),
    GatherKv,
    AttentionCore,
}

struct LayerScratch {
    scores: Buffer,
    selected: Buffer,
    gathered: FullAttentionMetalState,
}

/// Paper traffic for the exact f32, base=0, window=0, no-sinks decode path.
fn attention_traffic(dims: QsaDecodeDims, count: usize) -> (&'static str, usize) {
    let kv_bytes = count * dims.kv_heads * dims.head_dim * 4 * 2;
    if sdpa_2pass_enabled()
        && flash_sdpa_enabled()
        && matches!(dims.head_dim, 128 | 256)
        && dims.heads / dims.kv_heads > 1
        && dims.heads.is_multiple_of(dims.kv_heads)
        && count >= sdpa_2pass_min_len()
    {
        // Pass 1 writes partial vectors, sums and maxima; pass 2 reads them.
        let scratch_bytes = dims.heads * sdpa_2pass_blocks(count) * (dims.head_dim + 2) * 4 * 2;
        ("2-pass", kv_bytes + scratch_bytes)
    } else if flash_sdpa_enabled() && dims.head_dim <= 256 && dims.head_dim.is_multiple_of(32) {
        ("flash", kv_bytes)
    } else {
        // Three score writes, three softmax reads, then one read per output column.
        let scratch_bytes = dims.heads * count * 4 * (6 + dims.head_dim);
        ("naive", kv_bytes + scratch_bytes)
    }
}

fn profile_qsa_kernels(session: &FlashNextSession) -> DiagResult {
    let parts = session.qsa_profile_parts();
    let (executor, kernels, _, _) = session.head_parts();
    let (idx, dims) = (parts.idx, parts.dims);
    // position() is the next token: the last step has already appended this many rows.
    let visible = session.position();
    let complete = visible / idx.compress;
    let count = idx.keep * idx.compress + visible % idx.compress;
    let kv_dim = dims.kv_heads * dims.head_dim;
    let layers = parts.layers.len();
    assert_eq!(layers, 10, "expected the ten trunk QSA layers");
    assert!(complete > idx.keep, "the prompt must reach sparse QSA");
    assert!(parts.layers.iter().all(|(kv, _)| kv.len() == visible));

    // Production shares scratch across layers. Separate destinations retain each layer's
    // selection and gathered KV, so attention does not reread the last layer ten times.
    let scratch = (0..layers)
        .map(|_| {
            let mut gathered = parts.arena.full_attention_with_format(
                dims.dense_max,
                dims.heads,
                dims.kv_heads,
                dims.head_dim,
                KvFormat::F32,
                None,
            )?;
            gathered.set_gathered_len(count)?;
            Ok(LayerScratch {
                scores: executor.device().new_buffer(
                    parts.indexer.scores.length(),
                    MTLResourceOptions::StorageModeShared,
                ),
                selected: executor.device().new_buffer(
                    parts.indexer.selected.length(),
                    MTLResourceOptions::StorageModeShared,
                ),
                gathered,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let queue = executor.device().new_command_queue();
    let run = |kind: QsaKernel| -> Result<f64> {
        let command_buffer = queue.new_command_buffer();
        let guard = EncoderEndGuard::new(command_buffer.new_compute_command_encoder());
        let encoder = guard.encoder();
        for ((kv, state), scratch) in parts.layers.iter().zip(&scratch) {
            match kind {
                QsaKernel::IndexScores => {
                    encoder.set_compute_pipeline_state(&kernels.index_scores);
                    encoder.set_buffer(0, Some(&parts.indexer.q), 0);
                    encoder.set_buffer(1, Some(&state.pooled), 0);
                    encoder.set_buffer(2, Some(&scratch.scores), 0);
                    set_value(
                        encoder,
                        3,
                        &[idx.heads as u32, idx.head_dim as u32, complete as u32, 0],
                    );
                    crate::metal_backend::profile_dispatch();
                    encoder.dispatch_thread_groups(
                        MTLSize::new(complete.div_ceil(8) as u64, 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                QsaKernel::IndexTopk(variant) => {
                    encode_topk(
                        kernels,
                        encoder,
                        &scratch.scores,
                        &scratch.selected,
                        &parts.indexer.topk,
                        complete,
                        idx.keep,
                        variant,
                    )?;
                }
                QsaKernel::GatherKv => {
                    let (keys, values) = kv.dense_f32_buffers()?;
                    let (gathered_keys, gathered_values) = scratch.gathered.dense_f32_buffers()?;
                    encoder.set_compute_pipeline_state(&kernels.gather_kv);
                    encoder.set_buffer(0, Some(keys), 0);
                    encoder.set_buffer(1, Some(values), 0);
                    encoder.set_buffer(2, Some(&scratch.selected), 0);
                    encoder.set_buffer(3, Some(gathered_keys), 0);
                    encoder.set_buffer(4, Some(gathered_values), 0);
                    set_value(
                        encoder,
                        5,
                        &[
                            kv_dim as u32,
                            idx.keep as u32,
                            complete as u32,
                            visible as u32,
                        ],
                    );
                    set_value(encoder, 6, &(idx.compress as u32));
                    crate::metal_backend::profile_dispatch();
                    encoder.dispatch_threads(
                        MTLSize::new(kv_dim as u64, count as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                QsaKernel::AttentionCore => {
                    scratch.gathered.encode_attention_decode_windowed(
                        encoder,
                        &parts.scratch.q_roped,
                        &parts.scratch.scores,
                        &parts.scratch.ctx,
                        0,
                    )?;
                }
            }
            if !matches!(kind, QsaKernel::IndexTopk(_) | QsaKernel::AttentionCore) {
                post_dispatch_barrier(encoder);
            }
        }
        guard.end();
        gpu_ms(command_buffer)
    };

    let (attention, attention_bytes) = attention_traffic(dims, count);
    // B writes and merges 11/11/10-bit histogram rows. Only the active bins
    // count as traffic, even though all rows have a 2048-counter stride.
    let topk_histogram_bytes = complete.div_ceil(1024) * (2048 + 2048 + 1024) * 4 * 2;
    // Each slice writes one gt/eq pair, then SIMD 0 of each write group reads
    // preceding pairs once. Counts alias the histogram buffer after its merge.
    let topk_groups = complete.div_ceil(1024);
    let topk_count_bytes = (topk_groups + topk_groups * (topk_groups - 1) / 2) * 8;
    println!("QSA_STATE visible={visible} complete={complete} count={count} kv_dim={kv_dim} d_idx={} index_heads={} attention={attention}", idx.head_dim, idx.heads);
    println!("QSA_BYTES paper traffic, not measured DRAM; pooled/KV counted once despite head reuse; index_scores writes one f32/block; both top-k paths include keep u32 selection writes");
    println!("QSA_BYTES index_topk_decode_b dispatches_per_layer=8 score_passes=5 (3 radix + 1 slice count + 1 slice write), histogram_bytes_per_layer={topk_histogram_bytes} (11/11/10-bit rows write/read), count_bytes_per_layer={topk_count_bytes} (aliased scratch, includes preceding-slice reads), excludes small radix-state traffic; index_topk_oracle dispatches_per_layer=1 score_passes=5 (4 radix + 1 compaction), no device histogram/state traffic");
    println!("QSA_ATTENTION attention={attention} blocks={} scratch_bytes_per_layer={} (2-pass: partials+sums+maxs write/read; flash: none; naive: scores)", sdpa_2pass_blocks(count), attention_bytes - count * kv_dim * 4 * 2);
    // Dependencies are prepared outside each timed command buffer: scores before
    // top-k, selection before gather, and one real gathered KV per layer before SDPA.
    for (kind, name, bytes_per_layer) in [
        (
            QsaKernel::IndexScores,
            "index_scores",
            complete * idx.head_dim * 4 + complete * 4,
        ),
        (
            QsaKernel::IndexTopk(DecodeTopk::Oracle),
            "index_topk_oracle",
            complete * 4 * 5 + idx.keep * 4,
        ),
        // Match the decode default in attention::encode_indexer.
        (
            QsaKernel::IndexTopk(DecodeTopk::B),
            "index_topk_decode_b",
            complete * 4 * 5 + topk_histogram_bytes + topk_count_bytes + idx.keep * 4,
        ),
        (QsaKernel::GatherKv, "gather_kv", count * kv_dim * 4 * 2 * 2),
        (QsaKernel::AttentionCore, "attention_core", attention_bytes),
    ] {
        let (min_ms, med_ms) = measure_gpu(2, 7, || run(kind))?;
        let bytes = bytes_per_layer * layers;
        println!("QSA_KERNEL {name} layers={layers} min_ms={min_ms:.6} med_ms={med_ms:.6} bytes={bytes} gbps={:.3}", bytes as f64 / (min_ms * 1e6));
    }
    Ok(())
}

fn profile_bandwidth(device: &Device) -> Result<()> {
    const BYTES: u64 = 512 * 1024 * 1024;
    crate::MemoryGuard::process()
        .check_allocation(2 * BYTES)
        .map_err(InferError::MemoryGuard)?;
    let source = device.new_buffer(BYTES, MTLResourceOptions::StorageModePrivate);
    let target = device.new_buffer(BYTES, MTLResourceOptions::StorageModePrivate);
    let queue = device.new_command_queue();
    // Touch both fresh allocations before the warm-up to exclude first-use allocation.
    let command_buffer = queue.new_command_buffer();
    let blit = command_buffer.new_blit_command_encoder();
    blit.fill_buffer(&source, NSRange::new(0, BYTES), 0x5a);
    blit.fill_buffer(&target, NSRange::new(0, BYTES), 0xa5);
    blit.end_encoding();
    commit_and_wait(command_buffer)?;
    let (min_ms, _) = measure_gpu(1, 5, || {
        let command_buffer = queue.new_command_buffer();
        let blit = command_buffer.new_blit_command_encoder();
        blit.copy_from_buffer(&source, 0, &target, 0, BYTES);
        blit.end_encoding();
        gpu_ms(command_buffer)
    })?;
    println!("BW_PROBE blit bytes_per_buffer={BYTES} min_ms={min_ms:.6} warmup=1 samples=5");
    println!("BW_GBPS {:.3}", 2.0 * BYTES as f64 / (min_ms * 1e6));
    println!("BW_READ_GBPS {:.3}", BYTES as f64 / (min_ms * 1e6));
    Ok(())
}

#[test]
#[ignore = "profile: real weights including MTP, 4096-id prompt, idle GPU"]
fn profile_qwen4_verify_rows() -> DiagResult {
    let dir = local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing Qwen4 model directory")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let capacity = ids
        .len()
        .checked_add(5 * (4 + 10) + 16)
        .ok_or("capacity overflow")?;
    let ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    assert!(
        ckpt.config.mtp_layers > 0,
        "verify buffers require MTP weights"
    );
    assert_eq!(VERIFY_ROWS, 4);
    let mut session = FlashNextSession::open(ckpt, capacity, Some(&crate::MemoryGuard::process()))?;
    let profiled = session.profiler_mut().is_some();
    println!(
        "VERIFY_MODE prompt={} capacity={capacity} step_profiled={profiled} verify_profiled=false",
        ids.len()
    );
    // verify_with uses Encoders::single, so no per-brick verify report exists.
    // In profile mode the step denominator is instrumented; use profile=0 for ratios.
    if profiled {
        println!("VERIFY_PROFILE unavailable: verify uses Encoders::single; skipping 8 x verify(4); ratios use profiled single steps");
    }
    session.prefill(prefix)?;
    let mut next = session.greedy_step(last, false, false)?.argmax as usize;
    assert!(session.position() + 5 * (4 + 10) <= session.capacity());
    let mut step_ms = Vec::with_capacity(20);
    let mut verify_ms: [Vec<f64>; VERIFY_ROWS] = std::array::from_fn(|_| Vec::with_capacity(5));
    for _ in 0..5 {
        for _ in 0..4 {
            let started = Instant::now();
            let output = session.greedy_step(next, false, false)?;
            step_ms.push(started.elapsed().as_secs_f64() * 1e3);
            next = output.argmax as usize;
        }
        for (r, times) in verify_ms.iter_mut().enumerate() {
            let rows = r + 1;
            let tokens = [next; VERIFY_ROWS];
            let position = session.position();
            let started = Instant::now();
            let output = session.verify(&tokens[..rows])?;
            times.push(started.elapsed().as_secs_f64() * 1e3);
            next = output.last().ok_or("missing verification output")?.argmax as usize;
            // Accept all rows outside the timed verify call: it clears the pending
            // transaction without a rollback or another GPU submission.
            session.accept(rows - 1)?;
            assert_eq!(session.position(), position + rows);
        }
    }
    let (step_min, step_med) = min_median(&mut step_ms);
    for (r, times) in verify_ms.iter_mut().enumerate() {
        let rows = r + 1;
        let (min, med) = min_median(times);
        println!("VERIFY_ROWS R={rows} samples=5 min_ms={min:.6} med_ms={med:.6} step_samples=20 step_min_ms={step_min:.6} step_med_ms={step_med:.6} ratio_min={:.6} ratio_med={:.6}", min / (rows as f64 * step_min), med / (rows as f64 * step_med));
    }
    assert_eq!(session.position(), ids.len() + 5 * (4 + 10));
    Ok(())
}
