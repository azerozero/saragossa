//! Local probe using the actual first DeltaNet layer, including the loader's
//! concat/split decisions, weight offsets and activation conversion cost.

use super::matmul_u8::{U8TiledWeight, U8_PIPELINES};
use super::*;

enum Route<'a> {
    Current,
    DenseNax,
    Tile(&'a ComputePipelineState, usize, usize),
}

pub(crate) fn profile(
    ex: &MetalExecutor,
    layer: &MetalLinearAttnResidentDenseWeights,
    rows: usize,
) -> Result<()> {
    use MetalLinearAttnResidentPairWeights::{Concat, Split};
    assert!(ex.linear_nax_test_pipelines_available() && rows >= 32);
    assert!(layer.full.is_none(), "expected mixed u8 and dense gates");
    let source = format!(
        "{}#define DN_TILE_PROBE\n{}",
        flags::nax_source_prelude(),
        ex.na_source
    );
    let lib = compile_library(&ex.device, &source, true, "DeltaNet tile probe")?;
    let large = pipeline(&lib, &ex.device, "dn_m128n64")?;
    let mut list = Vec::new();
    for (pair, both, first, second) in [
        (&layer.qkv_z, "qkv+z", "qkv", "z"),
        (&layer.beta_gate, "b+a", "b", "a"),
    ] {
        match pair {
            Concat(w) => list.push((both, w)),
            Split {
                first: w1,
                second: w2,
            } => {
                list.push((first, w1));
                list.push((second, w2));
            }
        }
    }
    list.push(("out", &layer.out_proj));
    for (label, weight) in list {
        projection(ex, label, rows, weight, &large)?;
    }
    Ok(())
}

fn projection(
    ex: &MetalExecutor,
    label: &str,
    rows: usize,
    weight: &MetalLinearWeightBuffers,
    large: &ComputePipelineState,
) -> Result<()> {
    let n = ex.linear_weight_out_dim(weight);
    let k = ex.linear_weight_in_dim(weight);
    let input = ex.upload_f32_buffer(
        &crate::linear_attention::tests::DeterministicF32::new(71).fill(rows * k, -1.0, 1.0),
        "dn_tiles_x",
    )?;
    let lhs = ex.private_bf16_buffer(rows * k, "dn_tiles_lhs")?;
    let out = ex.uncached_f32_buffer(rows * n, "dn_tiles_out")?;
    let view = U8TiledWeight::from_weight(weight);
    let mut routes = vec![("current", Route::Current)];
    if let Some(v) = &view {
        assert_eq!(v.gs, 64);
        assert!(v.n.is_multiple_of(64) && v.offsets[0].is_multiple_of(16));
        let plan = ex
            .fast_u8_linear_plan(weight, rows)
            .expect("invariant: eligible FAST u8");
        for (i, bm, bn) in [
            (0, 32, 32),
            (1, 32, 32),
            (2, 32, 64),
            (3, 32, 64),
            (4, 64, 64),
            (5, 64, 64),
            (12, 64, 64),
        ] {
            if i != plan.pipeline {
                let pso = ex.qwen4_u8_tiled[i]
                    .as_ref()
                    .expect("invariant: M5 u8 pipeline");
                routes.push((U8_PIPELINES[i], Route::Tile(pso, bm, bn)));
            }
        }
        routes.push(("dn_m128n64", Route::Tile(large, 128, 64)));
        if ex.native_nax && crate::runtime_flags::qwen4_dn_u8_gemm().is_some() {
            use crate::runtime_flags::DnU8Gemm;
            for mode in [DnU8Gemm::Simd4x1, DnU8Gemm::Simd2x2] {
                let (name, pso) = ex.dn_u8_pipeline(mode)?.ok_or_else(|| {
                    InferError::Metal(format!("DeltaNet u8 {mode:?} unavailable for tile probe"))
                })?;
                routes.push((name, Route::Tile(pso, 64, 64)));
            }
        }
    } else {
        assert!(matches!(weight, MetalLinearWeightBuffers::Dense { .. }));
        routes.push(("gemm_nax_bf16_nt", Route::DenseNax));
    }
    let encode = |enc: &ComputeCommandEncoderRef, route: &Route<'_>| -> Result<()> {
        match *route {
            Route::Current if view.is_some() => {
                with_fast_matmuls(true, || {
                    ex.encode_prefill_projection_buffers(enc, &input, rows, k, weight, &out, false)
                })?;
            }
            Route::Current => {
                ex.encode_matmul_weight_buffers(enc, &input, rows, k, weight, &out, false)?;
            }
            Route::DenseNax => {
                assert!(ex.encode_linear_by_quant_shape(enc, &input, rows, k, weight, &out, true)?);
            }
            Route::Tile(pso, bm, bn) => {
                let v = view.as_ref().expect("invariant: u8 tile");
                let threads = (bm * bn / 32) as u64;
                assert_eq!(pso.thread_execution_width(), 32);
                assert!(pso.max_total_threads_per_threadgroup() >= threads);
                ex.encode_f32_to_bf16(enc, &input, &lhs, rows * k)?;
                enc.set_compute_pipeline_state(pso);
                enc.set_buffer(0, Some(&lhs), 0);
                enc.set_buffer(1, Some(v.packed), v.offsets[0]);
                enc.set_buffer(2, Some(v.scales), v.offsets[1]);
                enc.set_buffer(3, Some(v.biases), v.offsets[2]);
                enc.set_buffer(4, Some(&out), 0);
                set_u32_bytes(
                    enc,
                    5,
                    &[rows as u32, n as u32, k as u32, 1],
                    "dn_tile_dims",
                )?;
                enc.dispatch_thread_groups(
                    MTLSize::new((n / bn) as u64, rows.div_ceil(bm) as u64, 1),
                    MTLSize::new(threads, 1, 1),
                );
                post_dispatch_barrier_buffer(enc, &out);
            }
        }
        Ok(())
    };
    let mut reference = Vec::new();
    let mut samples = vec![Vec::new(); routes.len()];
    for round in 0..=6 {
        for j in 0..routes.len() {
            let i = if round % 2 == 0 {
                j
            } else {
                routes.len() - 1 - j
            };
            let (name, route) = &routes[i];
            let cb = ex.queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            if round == 0 {
                for row in [0, rows / 2, rows - 1] {
                    write_f32_buffer_at(&out, row * n, &vec![f32::NAN; n])?;
                }
                let paths = capture_dispatch_paths(|| encode(guard.encoder(), route))?;
                if i == 0 {
                    println!("{label} M={rows} N={n} K={k} selected={paths:?}");
                }
            } else {
                encode(guard.encoder(), route)?;
            }
            guard.end();
            commit_and_wait(cb)?;
            if round == 0 {
                // Check complete rows at the start, middle and masked tail.
                let mut values = Vec::new();
                for row in [0, rows / 2, rows - 1] {
                    values.extend(read_f32_buffer_at(&out, row * n, n)?);
                }
                assert!(values.iter().all(|v| v.is_finite()));
                if i == 0 {
                    reference = values;
                } else {
                    let peak = values
                        .iter()
                        .zip(&reference)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    println!("{label} {name} sampled_max_abs={peak:e}");
                    if view.is_some() {
                        assert!(
                            values
                                .iter()
                                .zip(&reference)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{label} {name} changed sampled bits"
                        );
                    }
                }
            } else {
                let ns = command_buffer_gpu_ns(cb);
                assert!(ns > 0);
                samples[i].push(ns);
            }
        }
    }
    let mut best = ("current", f64::INFINITY);
    let mut current = 0.0;
    for ((name, _), mut times) in routes.into_iter().zip(samples) {
        times.sort_unstable();
        let us = (times[2] + times[3]) as f64 / 2000.0;
        if name == "current" {
            current = us;
        }
        if us < best.1 {
            best = (name, us);
        }
        println!(
            "{label} {name} median_us={us:.2} speedup={:.3}x",
            current / us
        );
    }
    println!(
        "{label} fastest={} vs current {:.3}x",
        best.0,
        current / best.1
    );
    Ok(())
}
