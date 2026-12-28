//! Finite same-device witnesses. A host exp or tanh is not a Metal bit oracle.
use super::*;

fn both_modes(check: impl Fn(&mut MetalExecutor) -> Result<()>) -> Result<()> {
    // CI runs both. The audit runner isolates each mode in its own process
    // so even a panic or a driver failure cannot suppress the other result.
    let selected = std::env::var("SARAGOSSA_TEST_SIBLING_MODE").ok();
    assert!(matches!(
        selected.as_deref(),
        None | Some("fast" | "precise")
    ));
    let mut result = Ok(());
    for (fast, mode) in [(true, "fast"), (false, "precise")] {
        if selected.as_ref().is_some_and(|s| s != mode) {
            continue;
        }
        let outcome = with_metal_fast_math_override(fast, || check(&mut MetalExecutor::new()?));
        match &outcome {
            Ok(()) => eprintln!("sibling {mode} ok"),
            Err(error) => eprintln!("sibling {mode} error {error}"),
        }
        result = result.and(outcome);
    }
    result
}

fn same(label: &str, reference: &[u32], candidate: &[u32]) -> Result<()> {
    assert_eq!(reference.len(), candidate.len());
    if let Some(i) = reference.iter().zip(candidate).position(|(a, b)| a != b) {
        return Err(InferError::Metal(format!(
            "sibling mismatch {label} word {i} reference={:08x} candidate={:08x}",
            reference[i], candidate[i]
        )));
    }
    Ok(())
}

// Compile the runner's instrumented copies separately. Tracing can perturb
// contraction, so report both outputs and only compare uninstrumented kernels.
fn trace_prefill(
    ex: &MetalExecutor,
    family: &str,
    original: [u32; 3],
    run: impl Fn(&ComputePipelineState, u32, Option<&Buffer>) -> Result<Vec<u32>>,
) -> Result<()> {
    let Some(path) = std::env::var_os("SARAGOSSA_TEST_SIBLING_TRACE") else {
        return Ok(());
    };
    let source = std::fs::read_to_string(path)
        .map_err(|e| InferError::Metal(format!("trace source: {e}")))?;
    let lib = compile_library(&ex.device, &source, true, "prefill trace")?;
    for (variant, expected) in ["", "mid_", "long_"].into_iter().zip(original) {
        let name = format!("{family}_attention_prefill_{variant}f32");
        let pso = pipeline(&lib, &ex.device, &name)?;
        // Two scores, max, two shifts and exponentials, sum, reciprocal,
        // two output-pass shifts and two normalized weights at position 1.
        let buf = ex.buffer_from_slice(&[f32::NAN; 13], "trace")?;
        let words = run(&pso, 2, Some(&buf))?;
        let data = read_u32_buffer(&buf, 13)?;
        eprintln!(
            "prefill trace {name} original={expected:08x} instrumented={:08x} data={data:08x?}",
            words[128]
        );
    }
    Ok(())
}

struct Prefill<'a> {
    ex: &'a MetalExecutor,
    qkv: [Buffer; 3],
    d: usize,
    window: Option<u32>,
    scale: [f32; 2],
}

impl Prefill<'_> {
    fn pipelines(&self) -> [&ComputePipelineState; 3] {
        let ex = self.ex;
        if self.window.is_some() {
            [
                &ex.windowed_attention_prefill_f32,
                &ex.windowed_attention_prefill_mid_f32,
                &ex.windowed_attention_prefill_long_f32,
            ]
        } else {
            [
                &ex.causal_attention_prefill_f32,
                &ex.causal_attention_prefill_mid_f32,
                &ex.causal_attention_prefill_long_f32,
            ]
        }
    }

    fn run(
        &self,
        pipeline: &ComputePipelineState,
        seq: u32,
        rows: u32,
        trace: Option<&Buffer>,
    ) -> Result<Vec<u32>> {
        // Only dispatch the common prefix. This exercises the length guards
        // without a quadratic 2049-row fallback on the virtual CI GPU.
        let len = rows as usize * self.d;
        let out = self
            .ex
            .buffer_from_slice(&vec![f32::NAN; len], "sibling_attention")?;
        rows_exact_cb(self.ex, |enc| {
            enc.set_compute_pipeline_state(pipeline);
            for (slot, buffer) in self.qkv.iter().enumerate() {
                enc.set_buffer(slot as u64, Some(buffer), 0);
            }
            enc.set_buffer(3, Some(&out), 0);
            let dims = [seq, 1, 1, self.d as u32, self.window.unwrap_or(seq)];
            let dims = &dims[..if self.window.is_some() { 5 } else { 4 }];
            set_u32_bytes(enc, 4, dims, "dims")?;
            set_f32_bytes(enc, 5, &self.scale, "scale")?;
            if let Some(trace) = trace {
                enc.set_buffer(6, Some(trace), 0);
            }
            enc.dispatch_thread_groups(MTLSize::new(1, rows.into(), 1), MTLSize::new(256, 1, 1));
            Ok(())
        })?;
        let words = read_u32_buffer(&out, len)?;
        if trace.is_none() {
            assert!(words.iter().all(|&x| f32::from_bits(x).is_finite()));
        }
        Ok(words)
    }
}

fn prefill(ex: &MetalExecutor, window: Option<u32>) -> Result<()> {
    for (d, scale) in [
        (128, [f32::from_bits(0x3db5_04f3), 1.0]),
        (128, [0.0; 2]),
        (256, [0.0; 2]),
    ] {
        let mut q = vec![0.0_f32; d * 2049];
        let mut k = q.clone();
        let mut v = q.clone();
        q[d] = 1.0;
        k[0] = 2048.0;
        k[d] = 2049.0;
        v[d] = 1.0;
        // Repeat the pair with the first key evicted by a two-key window.
        q[2 * d] = 1.0;
        k[2 * d] = 2048.0;
        let input = Prefill {
            ex,
            qkv: [
                ex.buffer_from_slice(&q, "sibling_q")?,
                ex.buffer_from_slice(&k, "sibling_k")?,
                ex.buffer_from_slice(&v, "sibling_v")?,
            ],
            d,
            window,
            scale,
        };
        let [short, mid, long] = input.pipelines();
        let run = |pipeline: &ComputePipelineState,
                   seq: u32,
                   trace: Option<&Buffer>|
         -> Result<Vec<u32>> {
            let words = input.run(pipeline, seq, seq.min(3), trace)?;
            if trace.is_none() {
                assert!((0.5..0.6).contains(&f32::from_bits(words[d])));
            }
            Ok(words)
        };
        for seq in [2, 256, 257, 2048] {
            let stored = run(mid, seq, None)?;
            let recomputed = run(long, if seq == 2048 { 2049 } else { seq }, None)?;
            if seq <= 256 {
                let reference = run(short, seq, None)?;
                if seq == 2 && scale[1] == 1.0 && window != Some(2049) {
                    let family = if window.is_some() {
                        "windowed"
                    } else {
                        "causal"
                    };
                    if let Err(e) =
                        trace_prefill(ex, family, [reference[d], stored[d], recomputed[d]], run)
                    {
                        eprintln!("prefill trace error {e}");
                    }
                }
                same("short/long", &reference, &recomputed)?;
            }
            same("mid/long", &stored, &recomputed)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "synthetic Metal causal score rounding"]
fn causal_prefill_scores() -> Result<()> {
    both_modes(|ex| prefill(ex, None))
}

#[test]
#[ignore = "synthetic Metal windowed score rounding"]
fn windowed_prefill_scores() -> Result<()> {
    both_modes(|ex| {
        prefill(ex, Some(2))?;
        prefill(ex, Some(2049))
    })
}

// Exercise the entire dot tree and the ordered sum of weighted V rows.
// The same buffers feed all pipelines. None can see the extra key at
// 2048, and a 31-key window evicts its first key at query position 31.
fn dense_prefill(d: usize, window: Option<u32>) -> Result<()> {
    const ROWS: u32 = 64;
    both_modes(|ex| {
        let mut rng = crate::DeterministicSampler::new(0x5eed_2049);
        let mut random = || {
            (0..2049 * d)
                .map(|_| 2.0 * rng.next_unit_f32() - 1.0)
                .collect::<Vec<_>>()
        };
        let [q, k, v] = [random(), random(), random()];
        let input = Prefill {
            ex,
            qkv: [
                ex.buffer_from_slice(&q, "dense_q")?,
                ex.buffer_from_slice(&k, "dense_k")?,
                ex.buffer_from_slice(&v, "dense_v")?,
            ],
            d,
            window,
            scale: [0.0; 2], // Use the kernels' default rsqrt(d).
        };
        let [short, mid, long] = input.pipelines();
        let small = input.run(short, 256, ROWS, None)?;
        let stored = input.run(mid, 2048, ROWS, None)?;
        let recomputed = input.run(long, 2049, ROWS, None)?;
        // Save all rows before the first difference can terminate this test.
        // Each run gets a fresh path and one isolated math mode.
        if let Some(path) = std::env::var_os("SARAGOSSA_TEST_DENSE_CAPTURE") {
            use std::io::Write;
            let oracle =
                crate::test_support::prefill::attention_f64(&q[..small.len()], &k, &v, d, window);
            let mut bytes: Vec<_> = oracle.iter().flat_map(|x| x.to_le_bytes()).collect();
            for words in [&small, &stored, &recomputed] {
                bytes.extend(words.iter().flat_map(|x| x.to_le_bytes()));
            }
            std::fs::File::create_new(path)
                .and_then(|mut file| file.write_all(&bytes))
                .map_err(|e| InferError::Metal(format!("dense capture: {e}")))?;
        }
        same("short/mid", &small, &stored)?;
        for pos in 0..ROWS as usize {
            let row = pos * d..(pos + 1) * d;
            let reference = &stored[row.clone()];
            assert!(reference.iter().any(|&x| f32::from_bits(x) != 0.0));
            same(&format!("mid/long pos={pos}"), reference, &recomputed[row])?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "synthetic Metal dense causal prefill d128"]
fn causal_prefill_dense_d128() -> Result<()> {
    dense_prefill(128, None)
}

#[test]
#[ignore = "synthetic Metal dense causal prefill d256"]
fn causal_prefill_dense_d256() -> Result<()> {
    dense_prefill(256, None)
}

#[test]
#[ignore = "synthetic Metal dense windowed prefill d128"]
fn windowed_prefill_dense_d128() -> Result<()> {
    dense_prefill(128, Some(31))
}

#[test]
#[ignore = "synthetic Metal dense windowed prefill d256"]
fn windowed_prefill_dense_d256() -> Result<()> {
    dense_prefill(256, Some(31))
}

// Include 3.0 and adjacent words so a small change in fast::exp(-0.42)
// does not hide the division versus rounded reciprocal difference.
fn shared_values(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| f32::from_bits(3.0_f32.to_bits() - 32 + (i % 64) as u32))
        .collect()
}

#[test]
#[ignore = "synthetic Metal U8 down and shared epilogue"]
fn u8_down_shared() -> Result<()> {
    both_modes(|ex| {
        ex.kernel_profile.fused_moe_down_weighted_u8 = true;
        let experts = [
            test_expert_u8_group(64, 512, 64)?,
            test_expert_u8_group(64, 512, 64)?,
        ];
        let down = ex.stacked_moe_buffers(&experts)?.down;
        let ids = ex.buffer_from_slice(&[1_u32, 0], "ids")?;
        let scores = ex.buffer_from_slice(&[0.5_f32; 2], "scores")?;
        let shared = ex.buffer_from_slice(&shared_values(64), "shared")?;
        let gate = ex.buffer_from_slice(&[0.42_f32], "gate")?;
        for cancel in [false, true] {
            let mut input = [0.0_f32; 1024];
            if cancel {
                input[0] = 1.0;
                input[512] = -1.0;
            }
            let lhs = ex.buffer_from_slice(&input, "lhs")?;
            let residual =
                ex.buffer_from_slice(&[if cancel { -1.81_f32 } else { 0.0 }; 64], "residual")?;
            let routed = ex.uncached_f32_buffer(128, "routed")?;
            let split = ex.uncached_f32_buffer(64, "split")?;
            let fused = ex.uncached_f32_buffer(64, "fused")?;
            let mut owned = Vec::new();
            rows_exact_cb(ex, |enc| {
                ex.encode_gather_matmul(enc, &mut owned, &lhs, 2, &down, &ids, 2, &routed)?;
                ex.encode_weighted_sum_add_shared_topk(
                    enc, &routed, &scores, &residual, &shared, &gate, &split, 2, 64,
                )?;
                assert!(ex.encode_gather_down_weighted_shared_u8_gs64(
                    enc, &lhs, &down, &ids, &scores, &residual, &shared, &gate, &fused, 2
                )?);
                Ok(())
            })?;
            same(
                "u8",
                &read_u32_buffer(&split, 64)?,
                &read_u32_buffer(&fused, 64)?,
            )?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "synthetic Metal BM32 combine without MPP projections"]
fn bm32_shared() -> Result<()> {
    both_modes(|ex| {
        // Compile the actual two combine bodies in isolation on macOS 15.
        let seg = include_str!("../moe_seg.metal");
        let start = seg
            .find("kernel void moe_seg_weighted_sum(")
            .ok_or_else(|| InferError::Metal("missing segmented combine".into()))?;
        let source = format!(
            "#include <metal_stdlib>\nusing namespace metal;\n#define SEG_BM32 1\n\
             namespace moe_seg {{ using BF4 = metal::vec<bfloat, 4>; }}\n{}",
            &seg[start..]
        );
        let lib = compile_library(&ex.device, &source, true, "BM32 combine")?;
        let combine = pipeline(&lib, &ex.device, "moe_seg_weighted_sum")?;
        let fused = pipeline(&lib, &ex.device, "moe_seg_weighted_sum_shared")?;
        let gates = [
            0.42_f32,
            -32.0,
            -1.0,
            -1.0 / 8192.0,
            0.0,
            1.0 / 8192.0,
            1.0,
            32.0,
        ];
        let rows = gates.len();
        let n = rows * 2048;
        let shared = ex.buffer_from_slice(&shared_values(n), "shared")?;
        let gate = ex.buffer_from_slice(&gates, "gate")?;
        let inverse =
            ex.buffer_from_slice(&(0..(rows * 8) as u32).collect::<Vec<_>>(), "inverse")?;
        let scores = ex.buffer_from_slice(&vec![0.125_f32; rows * 8], "scores")?;
        // Each BF16 quartet decodes to 0, -1.8125 (near cancellation), 1 and -1.
        let sorted =
            ex.buffer_from_slice(&[0_u16, 0xbfe8, 0x3f80, 0xbf80].repeat(n * 2), "sorted")?;
        let a = ex.uncached_f32_buffer(n, "two_pass")?;
        let b = ex.uncached_f32_buffer(n, "combined")?;
        rows_exact_cb(ex, |enc| {
            for (pso, output, add) in [(&combine, &a, false), (&fused, &b, true)] {
                enc.set_compute_pipeline_state(pso);
                enc.set_buffer(0, Some(&sorted), 0);
                enc.set_buffer(1, Some(&inverse), 0);
                enc.set_buffer(2, Some(&scores), 0);
                enc.set_buffer(3, Some(output), 0);
                if add {
                    enc.set_buffer(4, Some(&shared), 0);
                    enc.set_buffer(5, Some(&gate), 0);
                }
                enc.dispatch_thread_groups(
                    MTLSize::new(rows as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
                post_dispatch_barrier(enc);
                if !add {
                    ex.encode_add_sigmoid_scaled_rows(enc, &shared, &gate, output, rows, 2048)?;
                }
            }
            Ok(())
        })?;
        same("bm32", &read_u32_buffer(&a, n)?, &read_u32_buffer(&b, n)?)
    })
}

// Both leaders are in block zero. Its best pair must also win the scan of
// the entire group. Check the real sampling route separately, including RNG.
fn top_one(ex: &MetalExecutor, logits: &BufferRef, scan: bool, cap: f32) -> Result<[u32; 3]> {
    let values = ex.uncached_f32_buffer(32, "values")?;
    let ids = ex.uncached_u32_buffer(32, "ids")?;
    let irregular = ex.uncached_u32_buffer(32, "irregular")?;
    let token = ex.new_u32_buffer(1, "token")?;
    let _ = lm_head::take_sampler_scan_runs();
    rows_exact_cb(ex, |enc| {
        let (pso, groups, width, slot) = if scan {
            (&ex.sample_topk_scan_blocks_f32, 1, 1024, 4)
        } else {
            (&ex.sample_topk_blocks_f32, 32, 256, 3)
        };
        assert!(pso.max_total_threads_per_threadgroup() >= width);
        enc.set_compute_pipeline_state(pso);
        enc.set_buffer(0, Some(logits), 0);
        enc.set_buffer(1, Some(&values), 0);
        enc.set_buffer(2, Some(&ids), 0);
        if scan {
            enc.set_buffer(3, Some(&irregular), 0);
        } else {
            set_u32_bytes(enc, 5, &[1], "run")?;
        }
        set_u32_bytes(enc, slot, &[8192, 1], "dims")?;
        set_f32_bytes(enc, slot + 1, &[cap], "cap")?;
        enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(width, 1, 1));
        crate::runtime_flags::with_sampler_topk_scan(scan, || {
            ex.encode_sample_rows_with_states(
                enc,
                logits,
                8192,
                &token,
                0,
                (1.0, 1.0, 1),
                &[7],
                Some(cap),
            )
        })
    })?;
    let runs = lm_head::take_sampler_scan_runs();
    assert_eq!(runs.len(), usize::from(scan));
    if scan {
        assert_eq!(read_u32_buffer(&runs[0], 1)?, [0], "scan fell back");
        assert_eq!(read_u32_buffer(&irregular, 32)?, [0; 32]);
    }
    let id = read_u32_buffer(&ids, 1)?[0];
    assert!(matches!(id, 17 | 18));
    let sampled = read_u32_buffer(&token, 1)?[0];
    assert_eq!(sampled, id);
    Ok([id, read_u32_buffer(&values, 1)?[0], sampled])
}

#[test]
#[ignore = "synthetic Metal softcap tie and adjacent logits"]
fn topk_softcap() -> Result<()> {
    both_modes(|ex| {
        flags::with_private_scratch_override(false, || {
            let mut logits = vec![-10.0_f32; 8192];
            let witness = 0x3f80_09e2;
            for first in (witness..=witness + 8).chain(witness - 8..witness) {
                logits[17] = f32::from_bits(first);
                logits[18] = f32::from_bits(first + 1);
                let input = ex.buffer_from_slice(&logits, "logits")?;
                for cap in [0.0, 30.0] {
                    let historical = top_one(ex, &input, false, cap)?;
                    let scan = top_one(ex, &input, true, cap)?;
                    if cap == 0.0 {
                        assert_eq!(historical, [18, first + 1, 18]);
                    }
                    same(
                        &format!("topk cap={cap} first={first:08x}"),
                        &historical,
                        &scan,
                    )?;
                }
            }
            Ok(())
        })
    })
}

#[test]
#[ignore = "synthetic Metal router cancellation across a 512-column boundary"]
fn dense_router_dot() -> Result<()> {
    both_modes(|ex| {
        let mut x = [0.0_f32; 2048];
        x[0] = 1.0;
        x[512] = -1.0;
        x[544] = -f32::EPSILON / 2.0;
        let lhs = ex.buffer_from_slice(&x, "lhs")?;
        let rhs = ex.buffer_from_slice(&vec![1.0_f32; 256 * 2048], "rhs")?;
        let run = |pso: &ComputePipelineState, grid: MTLSize, width| -> Result<Vec<u32>> {
            let out = ex.buffer_from_slice(&[f32::NAN; 256], "dot")?;
            rows_exact_cb(ex, |enc| {
                enc.set_compute_pipeline_state(pso);
                enc.set_buffer(0, Some(&lhs), 0);
                enc.set_buffer(1, Some(&rhs), 0);
                enc.set_buffer(2, Some(&out), 0);
                set_u32_bytes(enc, 3, &[1, 256, 2048], "dims")?;
                enc.dispatch_thread_groups(grid, MTLSize::new(width, 1, 1));
                Ok(())
            })?;
            let words = read_u32_buffer(&out, 256)?;
            assert!(words.iter().all(|&x| f32::from_bits(x).is_finite()));
            Ok(words)
        };
        let generic = run(&ex.dense_matmul_rhs_t_f32, MTLSize::new(256, 1, 1), 32)?;
        let fast = run(&ex.dense_qmv_fast_f32, MTLSize::new(1, 32, 1), 64)?;
        let wide = run(&ex.qwen4_dec_router_wide_f32, MTLSize::new(256, 1, 1), 32)?;
        same("wide", &fast, &wide)?;
        if flags::metal_fast_math_enabled() {
            same("dense", &generic, &fast)?;
        } else {
            // The generic reference only promises tolerance in precise mode.
            assert!(generic.iter().all(|&bits| bits == x[544].to_bits()));
            assert_close(bytemuck::cast_slice(&generic), bytemuck::cast_slice(&fast));
        }
        Ok(())
    })
}
