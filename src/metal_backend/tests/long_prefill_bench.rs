//! One full grid per command buffer. No model, route selection or host timing.
use super::*;
use crate::test_support::abba::{Arm, Plan};

const ROWS: usize = 4096;

#[test]
#[ignore = "synthetic long prefill benchmark with a baseline kernels.metal"]
fn long_prefill_abba() -> crate::golden::external::TestResult {
    let path = std::env::var_os("SARAGOSSA_TEST_PREFILL_BASELINE").ok_or("missing baseline")?;
    let source = std::fs::read_to_string(path)?;
    assert!(flags::metal_fast_math_enabled());
    let ex = MetalExecutor::new()?;
    let baseline = compile_library(&ex.device, &source, true, "baseline prefill")?;
    for (family, candidate) in [
        ("causal", &ex.causal_attention_prefill_long_f32),
        ("windowed", &ex.windowed_attention_prefill_long_f32),
    ] {
        let name = format!("{family}_attention_prefill_long_f32");
        let reference = pipeline(&baseline, &ex.device, &name)?;
        for d in [128, 256] {
            measure(&ex, family, d, &reference, candidate)?;
        }
    }
    Ok(())
}

fn measure(
    ex: &MetalExecutor,
    family: &str,
    d: usize,
    reference: &ComputePipelineState,
    candidate: &ComputePipelineState,
) -> Result<()> {
    let windowed = family == "windowed";
    let dims = [ROWS as u32, 1, 1, d as u32, 1024];
    let dims = &dims[..if windowed { 5 } else { 4 }];
    // Gemma 4 supplies unit scale. Causal attention uses rsqrt(d).
    let scale = if windowed { [1.0; 2] } else { [0.0; 2] };
    let input = |seed| ex.buffer_from_slice(&rows_exact_lhs(ROWS, d, seed, 0.25), "prefill input");
    let (q, k, v) = (input(1)?, input(2)?, input(3)?);
    let output = || ex.buffer_from_slice(&vec![f32::NAN; ROWS * d], "prefill output");
    let (a, b) = (output()?, output()?);
    for block in 0..12 {
        let plan = Plan {
            block,
            reverse: block % 2 == 1,
            warm_b_first: block % 4 >= 2,
            single: None,
        };
        let mut times = Vec::new();
        for slot in plan.slots() {
            let (pso, out) = match slot.arm {
                Arm::A => (reference, &a),
                Arm::B => (candidate, &b),
            };
            let cb = ex.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(pso);
            for (i, buf) in [&q, &k, &v, out].into_iter().enumerate() {
                enc.set_buffer(i as u64, Some(buf), 0);
            }
            set_u32_bytes(enc, 4, dims, "dims")?;
            set_f32_bytes(enc, 5, &scale, "scale")?;
            enc.dispatch_thread_groups(MTLSize::new(1, ROWS as u64, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
            commit_and_wait(cb)?;
            let ns = command_buffer_gpu_ns(cb);
            assert!(ns > 0, "missing GPU timestamps");
            if !slot.warm {
                times.push(ns);
            }
        }
        eprintln!(
            "long prefill {family} rows={ROWS} d={d} block={block} order={} ns={times:?}",
            plan.order()
        );
    }
    for out in [&a, &b] {
        let values = read_f32_buffer(out, ROWS * d)?;
        assert!(values.iter().all(|x| x.is_finite()));
        assert!(values.iter().any(|&x| x != 0.0));
    }
    Ok(())
}
