//! Per-hop GPU latency probe: same dependency graph as DeepFilterNet3.
//!
//! This is not a Metal port of the model: each layer is replaced by a
//! matrix-vector product with the same MAC count, chained serially in one
//! command buffer per hop. The measurement is a lower bound on the cost of a
//! real GPU port (dispatch, wait and execution of about 40 dependent kernels).
//!
//! NOTE: the wait goes through `commit_and_wait` (status checked, GPU share):
//! at a 100 % GPU share, the per-command-buffer overhead is a few reads.

use metal::{Device, MTLResourceOptions, MTLSize};

use crate::metal_backend::{
    checked_buffer, command_buffer_gpu_ns, commit_and_wait, compile_library, pipeline,
    shared_f32_buffer,
};
use crate::Result;

/// (rows, columns) of the equivalent products of one DFN3 step, in graph order.
const LAYERS: &[(u64, u64)] = &[
    (2048, 9),  // erb_conv0
    (1024, 67), // erb_conv1 (dw + 1×1)
    (512, 67),  // erb_conv2
    (512, 67),  // erb_conv3
    (6144, 9),  // df_conv0 grouped
    (6144, 64), // df_conv0 1×1
    (3072, 67), // df_conv1
    (512, 96),  // df_fc_emb
    (256, 32),  // enc lin_in
    (768, 256), // enc GRU ih
    (768, 256), // enc GRU hh
    (512, 16),  // enc lin_out
    (256, 32),  // erb lin_in
    (768, 256), // erb GRU l0 ih
    (768, 256), // erb GRU l0 hh
    (768, 256), // erb GRU l1 ih
    (768, 256), // erb GRU l1 hh
    (512, 16),  // erb lin_out
    (512, 65),  // conv3p + convt3
    (512, 64),  // conv2p
    (1024, 67), // convt2
    (1024, 64), // conv1p
    (2048, 67), // convt1
    (2048, 64), // conv0p
    (32, 192),  // conv0_out
    (256, 64),  // df lin_in
    (768, 256), // df GRU l0 ih
    (768, 256), // df GRU l0 hh
    (768, 256), // df GRU l1 ih
    (768, 256), // df GRU l1 hh
    (256, 32),  // df_skip
    (960, 16),  // df_out
    (960, 160), // df_convp grouped
    (960, 10),  // df_convp 1×1
    (481, 32),  // ERB mask + deep filter
];

const SRC: &str = r"
#include <metal_stdlib>
using namespace metal;
kernel void matvec(device const float* w [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint2& dims [[buffer(3)]],
                   uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (row >= dims.x) return;
    float acc = 0.0f;
    for (uint c = lane; c < dims.y; c += 32) acc += w[row * dims.y + c] * x[c];
    acc = simd_sum(acc);
    if (lane == 0) y[row] = tanh(acc);
}
";

fn stats(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[(v.len() - 1) * 99 / 100])
}

#[test]
#[ignore = "GPU measurement; run under the GPU lock"]
fn dfn3_gpu_hop_latency_probe() -> Result<()> {
    let device = Device::system_default().expect("invariant: Metal GPU present");
    let lib = compile_library(&device, SRC, true, "DFN3 probe")?;
    let pso = pipeline(&lib, &device, "matvec")?;
    let queue = device.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;
    let weights = LAYERS
        .iter()
        .map(|&(r, c)| shared_f32_buffer(&device, &vec![0.01_f32; (r * c) as usize]))
        .collect::<Result<Vec<_>>>()?;
    let a = checked_buffer(&device, 8192 * 4, shared)?;
    let b = checked_buffer(&device, 8192 * 4, shared)?;
    let macs: u64 = LAYERS.iter().map(|&(r, c)| r * c).sum();

    let (mut empty, mut wall, mut gpu) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..1200 {
        let t0 = std::time::Instant::now();
        let cb = queue.new_command_buffer();
        commit_and_wait(cb)?;
        if i >= 200 {
            empty.push(t0.elapsed().as_secs_f64() * 1e6);
        }
    }
    for i in 0..1200 {
        let t0 = std::time::Instant::now();
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        for (k, (&(r, c), w)) in LAYERS.iter().zip(&weights).enumerate() {
            let (x, y) = if k % 2 == 0 { (&a, &b) } else { (&b, &a) };
            let dims = [r as u32, c as u32];
            enc.set_buffer(0, Some(w), 0);
            enc.set_buffer(1, Some(x), 0);
            enc.set_buffer(2, Some(y), 0);
            enc.set_bytes(3, 8, dims.as_ptr().cast());
            enc.dispatch_thread_groups(MTLSize::new(r, 1, 1), MTLSize::new(32, 1, 1));
        }
        enc.end_encoding();
        commit_and_wait(cb)?;
        if i >= 200 {
            wall.push(t0.elapsed().as_secs_f64() * 1e6);
            gpu.push(command_buffer_gpu_ns(cb) as f64 / 1e3);
        }
    }
    let ((e50, e99), (w50, w99), (g50, g99)) = (stats(empty), stats(wall), stats(gpu));
    eprintln!(
        "dfn3 GPU probe ({} kernels, {:.2} MMAC/hop): empty CB p50 {e50:.0} µs p99 {e99:.0}; \
         hop wall p50 {w50:.0} µs p99 {w99:.0}; GPU time p50 {g50:.0} µs p99 {g99:.0}",
        LAYERS.len(),
        macs as f64 / 1e6
    );
    Ok(())
}
