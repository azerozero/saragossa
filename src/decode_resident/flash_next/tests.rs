//! CPU oracles of the resident Flash-Next bricks, at real dimensions.

#[cfg(feature = "devtools")]
pub(super) mod abba;
#[cfg(feature = "devtools")]
mod decode_abba;
#[cfg(feature = "devtools")]
mod decode_defaults;
#[cfg(feature = "devtools")]
mod dn_measure;
mod draft_head;
#[cfg(feature = "devtools")]
mod encode_ahead;
mod hc_decode;
mod hc_down;
mod hc_fast;
#[cfg(feature = "devtools")]
mod layer_limit;
#[cfg(feature = "devtools")]
mod moe_decode;
mod moe_fast;
#[cfg(feature = "devtools")]
mod moe_seg_ttft;
#[cfg(feature = "devtools")]
mod ops;
mod ple_hc_rows;
#[cfg(feature = "devtools")]
pub(super) mod prefill_ttft;
mod qsa_indexed_ar;
mod qsa_scores;
mod qsa_seed;
mod qsa_stage;
mod shared_u8;
#[cfg(feature = "devtools")]
mod suffix;
#[cfg(feature = "devtools")]
mod verify_f;

use std::process::Command;

use metal::{Buffer, MTLResourceOptions};

use super::attention::{dense_max_visible, encode_qsa, QsaDecodeDims, QsaLayerWeights, QsaScratch};
use super::hc::{encode_hc_combine, encode_hc_mix, HcDecode, HcDims, HcScratch, HcWeights};
use super::kernels::FlashNextKernels;
use super::ple::{encode_ple, PleScratch, PleState, PleWeights};
use super::session::FlashNextSession;
use crate::decode_resident::utils::bf16_round_f32;
use crate::linear_attention::tests::DeterministicF32;
use crate::metal_backend::{
    commit_and_wait, read_f32_buffer, MetalExecutor, MetalLinearWeightBuffers,
};
use crate::qwen4_exp::math::relative_error;
use crate::qwen4_exp::residual::{combine, GatedResidual};
use crate::test_support::metal_executor as executor;
use crate::{AffineQuantizedTensor, InferError, LinearWeight, Result, Tensor};

/// Start a fresh test process so cached flags cannot leak between cases.
pub(super) fn flag_child(module: &str, test: &str) -> Command {
    let (_, module) = module
        .split_once("::")
        .expect("invariant: nested test module");
    let exe = std::env::current_exe().expect("invariant: current test executable");
    let mut command = Command::new(exe);
    let path = format!("{module}::{test}");
    command.args(["--exact", &path, "--test-threads=1"]);
    for (name, _) in std::env::vars_os() {
        if name
            .to_str()
            .is_some_and(|n| n.starts_with("SARAGOSSA_") || n.starts_with("RETI_"))
        {
            command.env_remove(name);
        }
    }
    command
}

pub(super) fn check_child(command: &mut Command, key: &str, mode: &str) {
    let output = command
        .env(key, mode)
        .output()
        .expect("invariant: child test");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{mode}: {stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Length of a brick oracle: `default`, or `SARAGOSSA_FLASH_NEXT_STEPS`
/// for the long bisection (up to 2051 positions).
fn oracle_steps(default: usize) -> usize {
    crate::runtime_flags::env_var("SARAGOSSA_FLASH_NEXT_STEPS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn buffer(executor: &MetalExecutor, data: &[f32]) -> Buffer {
    executor.device().new_buffer_with_data(
        data.as_ptr().cast(),
        std::mem::size_of_val(data) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn zeros(executor: &MetalExecutor, len: usize) -> Buffer {
    buffer(executor, &vec![0.0; len])
}

/// u8 gs64 weights (q4e8 format of the hc projections) and their dequantization,
/// the single truth shared by CPU and GPU.
fn u8_weight(
    executor: &MetalExecutor,
    rng: &mut DeterministicF32,
    rows: usize,
    cols: usize,
    scale: f32,
) -> Result<(MetalLinearWeightBuffers, Tensor)> {
    affine_weight(executor, rng, rows, cols, scale, 8)
}

/// Affine gs64 weights of `bits` bits, scales and biases rounded to bf16.
fn affine_weight(
    executor: &MetalExecutor,
    rng: &mut DeterministicF32,
    rows: usize,
    cols: usize,
    scale: f32,
    bits: usize,
) -> Result<(MetalLinearWeightBuffers, Tensor)> {
    let quantized = affine_quantized(rng, rows, cols, scale, bits)?;
    let reference = quantized.dequantize()?;
    let gpu = executor.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(quantized),
        "flash_next_hc_test",
    )?;
    Ok((gpu, reference))
}

/// Random affine gs64 weights, scales and biases rounded to bf16.
fn affine_quantized(
    rng: &mut DeterministicF32,
    rows: usize,
    cols: usize,
    scale: f32,
    bits: usize,
) -> Result<AffineQuantizedTensor> {
    let dense = Tensor::from_vec(vec![rows, cols], rng.fill(rows * cols, -scale, scale))?;
    let raw = AffineQuantizedTensor::quantize(&dense, 64, bits)?;
    // bf16 scales and biases, as in the checkpoint: the GPU reads them as bf16.
    let bf16 = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| bf16_round_f32(*x)).collect() };
    AffineQuantizedTensor::new(
        raw.packed_shape(),
        raw.packed_data().to_vec(),
        Tensor::from_vec(raw.scales_shape().to_vec(), bf16(&raw.scales_f32()))?,
        Tensor::from_vec(raw.biases_shape().to_vec(), bf16(&raw.biases_f32()))?,
        64,
        bits,
    )
}

/// Hyper-connection at real dimensions (4 streams × 2560, rank 320): branch
/// input, injection and combination against the CPU `GatedResidual`; final
/// mixer (without injection) included.
#[test]
fn flash_next_hc_mix_and_combine_match_cpu_at_real_dims() -> Result<()> {
    let Some(executor) = executor()? else {
        return Ok(());
    };
    let kernels = FlashNextKernels::new(executor.device())?;
    let dims = HcDims {
        hidden: 2560,
        hc: 4,
        lowrank: 320,
        eps: 1.0e-6,
    };
    let width = dims.width();
    let mut rng = DeterministicF32::new(0x4ec0_0004);
    let norm = rng.fill(width, -0.3, 0.3);
    let (down_gpu, down) = u8_weight(&executor, &mut rng, dims.lowrank, width, 0.05)?;
    let (up_gpu, up) = u8_weight(&executor, &mut rng, width, dims.lowrank, 0.2)?;
    let inject_w = Tensor::from_vec(vec![dims.hc, width], rng.fill(dims.hc * width, -0.02, 0.02))?;
    let inject_gpu = buffer(&executor, inject_w.data());
    let h_data = rng.fill(width, -2.0, 2.0);
    let f_data = rng.fill(dims.hidden, -1.0, 1.0);
    let h = Tensor::from_vec(vec![1, width], h_data.clone())?;
    let f = Tensor::from_vec(vec![1, dims.hidden], f_data.clone())?;

    let scratch = HcScratch {
        normed_bf16: None,
        normed: zeros(&executor, width),
        low: zeros(&executor, dims.lowrank),
        up: zeros(&executor, width),
        inject: zeros(&executor, dims.hc * super::hc::INJECT_CHUNKS),
        down_partial: zeros(&executor, dims.lowrank * super::hc::DOWN_CHUNKS),
    };
    // Dense f32 Down: falls back to the standard qmv (a single slice, SiLU in place).
    let down_dense_gpu = executor.resolve_linear_weight_buffers(
        &LinearWeight::Dense(down.clone()),
        "flash_next_down_dense",
    )?;
    for (with_inject, dense_down) in [(true, false), (false, false), (true, true)] {
        let cpu = GatedResidual {
            norm: norm.clone(),
            down: down.clone(),
            up: up.clone(),
            inject: with_inject.then(|| inject_w.clone()),
        };
        let mixed = cpu.mix(&h, dims.hc, dims.hidden, dims.eps)?;
        let gpu_weights = HcWeights {
            norm: buffer(&executor, &norm),
            down: if dense_down {
                down_dense_gpu.clone()
            } else {
                down_gpu.clone()
            },
            up: up_gpu.clone(),
            inject: with_inject.then(|| inject_gpu.clone()),
            up_mix: None,
            inject_bf16: None,
        };
        let h_buf = buffer(&executor, &h_data);
        let f_buf = buffer(&executor, &f_data);
        let x_buf = zeros(&executor, dims.hidden);
        let out_buf = zeros(&executor, width);
        let queue = executor.device().new_command_queue();
        let command_buffer = queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encode_hc_mix(
            &kernels,
            &executor,
            encoder,
            &gpu_weights,
            &scratch,
            dims,
            &h_buf,
            &x_buf,
            &mut HcDecode::default(),
            #[cfg(feature = "devtools")]
            None,
        )?;
        if with_inject {
            encode_hc_combine(&kernels, encoder, &scratch, dims, &h_buf, &f_buf, &out_buf)?;
        }
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;

        let x = read_f32_buffer(&x_buf, dims.hidden)?;
        let (err, max) = relative_error(&x, mixed.input.data());
        assert!(
            err <= 1.0e-5,
            "branch input (injection {with_inject}, dense Down {dense_down}): {err} (max {max})"
        );
        if let Some(inject) = mixed.inject {
            let expected = combine(&h, &f, &inject, dims.hc)?;
            let out = read_f32_buffer(&out_buf, width)?;
            let (err, max) = relative_error(&out, expected.data());
            assert!(err <= 1.0e-6, "combination: {err} (max {max})");
        }
    }
    Ok(())
}

/// Resident PLE step by step (4 streams × 2560, 2560-byte table, k4 conv
/// dilated by 3) against the uncached CPU `ple` over 14 tokens: the 9-column
/// ring wraps around. A reset then replays the first steps identically.
#[test]
fn flash_next_ple_steps_match_cpu_sequence_and_reset() -> Result<()> {
    use crate::qwen4_exp::ngram::NgramContext;
    use crate::qwen4_exp::ple::{ple, PleWeights as CpuPle};
    use crate::safetensor::f8_e4m3_to_f32;
    let Some(executor) = executor()? else {
        return Ok(());
    };
    let kernels = FlashNextKernels::new(executor.device())?;
    let dims = HcDims {
        hidden: 2560,
        hc: 4,
        lowrank: 320,
        eps: 1.0e-6,
    };
    let (width, ple_dim, tokens, scale) = (dims.width(), 2560, 14, 3.0e-3_f32);
    let mut rng = DeterministicF32::new(0x0091_e000);
    let (key_gpu, key) = u8_weight(&executor, &mut rng, width, ple_dim, 0.05)?;
    let (value_gpu, value) = u8_weight(&executor, &mut rng, dims.hidden, ple_dim, 0.05)?;
    let norm_key = rng.fill(width, -0.2, 0.2);
    let norm_query = rng.fill(width, -0.2, 0.2);
    let norm_conv = rng.fill(width, -0.2, 0.2);
    let conv = rng.fill(width * 4, -0.5, 0.5);
    let lut: Vec<f32> = (0..=255_u8)
        .map(|b| f8_e4m3_to_f32(b).map_or(f32::NAN, |v| v * scale))
        .collect();
    // Bytes without NaN (0x7F, 0xFF), including signed zeros.
    let bytes: Vec<u8> = (0..tokens * ple_dim)
        .map(|i| {
            let b = (rng.next_in(0.0, 254.0) as u8).wrapping_add(i as u8 % 3);
            if b & 0x7f == 0x7f {
                0x80
            } else {
                b
            }
        })
        .collect();
    let emb: Vec<f32> = bytes.iter().map(|&b| lut[usize::from(b)]).collect();
    let h_all = rng.fill(tokens * width, -2.0, 2.0);
    let cpu_w = CpuPle {
        key_proj: key,
        value_proj: value,
        norm_key: norm_key.clone(),
        norm_query: norm_query.clone(),
        norm_conv: norm_conv.clone(),
        conv: conv.clone(),
        kernel: 4,
        dilation: 3,
    };
    let expected = ple(
        &Tensor::from_vec(vec![tokens, width], h_all.clone())?,
        &Tensor::from_vec(vec![tokens, ple_dim], emb.clone())?,
        &cpu_w,
        dims.hc,
        dims.hidden,
        dims.eps,
    )?;

    let mut weights = PleWeights {
        key_proj: key_gpu,
        value_proj: value_gpu,
        norm_key: buffer(&executor, &norm_key),
        norm_query: buffer(&executor, &norm_query),
        norm_conv: buffer(&executor, &norm_conv),
        conv: buffer(&executor, &conv),
        lut: Some(buffer(&executor, &lut)),
        kernel: 4,
        dilation: 3,
        ple_dim,
    };
    let scratch = PleScratch {
        emb: zeros(&executor, ple_dim),
        key: zeros(&executor, width),
        key_normed: zeros(&executor, width),
        value: zeros(&executor, dims.hidden),
        query: zeros(&executor, width),
        gated: zeros(&executor, width),
        normed: zeros(&executor, width),
    };
    let mut state = PleState {
        bytes: executor
            .device()
            .new_buffer(ple_dim as u64, MTLResourceOptions::StorageModeShared),
        ring: zeros(&executor, 9 * width),
        context: NgramContext::new(3, 0),
        step: 0,
    };
    let queue = executor.device().new_command_queue();
    let run = |weights: &PleWeights, state: &mut PleState, t: usize| -> Result<Vec<f32>> {
        let input = if weights.lut.is_some() {
            state.stage_bytes(&bytes[t * ple_dim..(t + 1) * ple_dim])?;
            state.bytes.clone()
        } else {
            buffer(&executor, &emb[t * ple_dim..(t + 1) * ple_dim])
        };
        let h = buffer(&executor, &h_all[t * width..(t + 1) * width]);
        let out = zeros(&executor, width);
        let command_buffer = queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encode_ple(
            &kernels, &executor, encoder, weights, state, &input, &scratch, dims, &h, &out,
        )?;
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        read_f32_buffer(&out, width)
    };
    let mut first = Vec::new();
    for t in 0..tokens {
        let got = run(&weights, &mut state, t)?;
        let want = &expected.data()[t * width..(t + 1) * width];
        let reference: Vec<f32> = want
            .iter()
            .zip(&h_all[t * width..(t + 1) * width])
            .map(|(p, h)| h + p)
            .collect();
        let (err, max) = relative_error(&got, &reference);
        assert!(err <= 1.0e-5, "PLE step {t}: {err} (max {max})");
        if t < 3 {
            first.push(got);
        }
    }
    state.reset(3, 0);
    for (t, before) in first.iter().enumerate() {
        assert_eq!(
            &run(&weights, &mut state, t)?,
            before,
            "step {t} after reset"
        );
    }
    // The Qwen4-MoE affine table directly provides the same f32 rows.
    weights.lut = None;
    state.reset(3, 0);
    for (t, before) in first.iter().enumerate() {
        assert_eq!(
            &run(&weights, &mut state, t)?,
            before,
            "affine input at step {t}"
        );
    }
    Ok(())
}

fn qsa_scratch(executor: &MetalExecutor, dims: QsaDecodeDims, capacity: usize) -> QsaScratch {
    let q_dim = dims.heads * dims.head_dim;
    let kv_dim = dims.kv_heads * dims.head_dim;
    QsaScratch {
        q_gate: zeros(executor, 2 * q_dim),
        q_raw: zeros(executor, q_dim),
        gate: zeros(executor, q_dim),
        q_roped: zeros(executor, q_dim),
        k_raw: zeros(executor, kv_dim),
        k_roped: zeros(executor, kv_dim),
        v: zeros(executor, kv_dim),
        scores: zeros(executor, dims.heads * capacity),
        ctx: zeros(executor, q_dim),
        gated: zeros(executor, q_dim),
    }
}

/// Resident QSA attention in the dense regime (24 heads, 2 KV, d256, RoPE 64,
/// θ = 1e7, interleaved `q_proj`) step by step against the uncached CPU `qsa` over
/// 40 tokens; then explicit refusal of a position ≥ 2051.
#[test]
fn flash_next_qsa_dense_steps_match_cpu_sequence() -> Result<()> {
    use crate::decode_resident::DecodeResidentState;
    use crate::qwen4_exp::attention::{qsa, QsaDims, QsaWeights as CpuQsa};
    let Some(executor) = executor()? else {
        return Ok(());
    };
    let arena = DecodeResidentState::new(executor.device().clone())?;
    let kernels = FlashNextKernels::new(executor.device())?;
    let dims = QsaDecodeDims {
        hidden: 2560,
        heads: 24,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        eps: 1.0e-6,
        dense_max: dense_max_visible(2048, 4),
        query_offset: 0,
        index_query_offset: 0,
    };
    let (tokens, q_dim, kv_dim) = (oracle_steps(40), 24 * 256, 2 * 256);
    let mut rng = DeterministicF32::new(0x05a0_0024);
    let (q_gpu, q_w) = u8_weight(&executor, &mut rng, 2 * q_dim, dims.hidden, 0.04)?;
    let (k_gpu, k_w) = u8_weight(&executor, &mut rng, kv_dim, dims.hidden, 0.04)?;
    let (v_gpu, v_w) = u8_weight(&executor, &mut rng, kv_dim, dims.hidden, 0.04)?;
    let (o_gpu, o_w) = u8_weight(&executor, &mut rng, dims.hidden, q_dim, 0.02)?;
    let q_norm = rng.fill(256, -0.3, 0.3);
    let k_norm = rng.fill(256, -0.3, 0.3);
    let x = rng.fill(tokens * dims.hidden, -1.0, 1.0);
    let cpu_w = CpuQsa {
        q_proj: q_w,
        k_proj: k_w,
        v_proj: v_w,
        o_proj: o_w,
        q_norm: q_norm.clone(),
        k_norm: k_norm.clone(),
        index_qk: Tensor::from_vec(
            vec![5 * 128, dims.hidden],
            rng.fill(5 * 128 * 2560, -0.02, 0.02),
        )?,
        index_q_norm: vec![0.0; 128],
        index_k_norm: vec![0.0; 128],
    };
    let cpu_dims = QsaDims {
        heads: 24,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 1.0e7,
        index_heads: 4,
        index_head_dim: 128,
        budget: 2048,
        compress: 4,
        eps: 1.0e-6,
    };
    let expected = qsa(
        &Tensor::from_vec(vec![tokens, dims.hidden], x.clone())?,
        &cpu_w,
        cpu_dims,
        None,
    )?
    .output;

    let one_plus = |w: &[f32]| -> Vec<f32> { w.iter().map(|v| 1.0 + v).collect() };
    let weights = QsaLayerWeights {
        q_proj: q_gpu,
        k_proj: k_gpu,
        v_proj: v_gpu,
        o_proj: o_gpu,
        q_norm: buffer(&executor, &one_plus(&q_norm)),
        k_norm: buffer(&executor, &one_plus(&k_norm)),
        freqs: buffer(&executor, &crate::rope::inv_freq(64, 1.0e7)),
        indexer: None,
    };
    let capacity = tokens.max(64);
    let scratch = qsa_scratch(&executor, dims, capacity);
    let mut kv = arena.full_attention_dense(capacity, 24, 2, 256, false)?;
    let queue = executor.device().new_command_queue();
    for t in 0..tokens {
        let x_buf = buffer(&executor, &x[t * dims.hidden..(t + 1) * dims.hidden]);
        let out = zeros(&executor, dims.hidden);
        let command_buffer = queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encode_qsa(
            &arena, &kernels, &executor, encoder, &mut kv, &weights, &scratch, dims, None, t,
            &x_buf, &out,
        )?;
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let got = read_f32_buffer(&out, dims.hidden)?;
        let want = &expected.data()[t * dims.hidden..(t + 1) * dims.hidden];
        let (err, max) = relative_error(&got, want);
        assert!(err <= 1.0e-5, "dense QSA step {t}: {err} (max {max})");
    }
    let command_buffer = queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let x_buf = zeros(&executor, dims.hidden);
    let refused = encode_qsa(
        &arena,
        &kernels,
        &executor,
        encoder,
        &mut kv,
        &weights,
        &scratch,
        dims,
        None,
        dims.dense_max,
        &x_buf,
        &x_buf,
    );
    encoder.end_encoding();
    assert!(refused.is_err(), "position 2051 accepted");
    Ok(())
}

/// The Flash-Next KV stays f32 under a format override (bf16 or quantized).
#[cfg(feature = "devtools")]
#[test]
fn flash_next_kv_format_is_pinned_to_f32() -> Result<()> {
    use crate::decode_resident::{with_kv_format_override, DecodeResidentState, KvFormat};
    let Some(executor) = executor()? else {
        return Ok(());
    };
    let arena = DecodeResidentState::new(executor.device().clone())?;
    for format in [KvFormat::Bf16, KvFormat::Q8] {
        let kv = with_kv_format_override(format, || {
            arena.full_attention_with_format(16, 24, 2, 256, KvFormat::F32, None)
        })?;
        assert_eq!(kv.format(), KvFormat::F32, "override {format:?}");
    }
    Ok(())
}

/// `input_ids` of the N2 golden `layers.safetensors` (real text).
fn n2_input_ids(golden: &std::path::Path) -> Vec<usize> {
    let path = golden.join("layers.safetensors");
    let header = crate::qwen_loader::read_shard_header(&path).expect("invariant: golden readable");
    let entry = header
        .tensors
        .get("input_ids")
        .expect("invariant: input_ids");
    let mut bytes = vec![0_u8; entry.data_offsets[1] - entry.data_offsets[0]];
    crate::safetensor::pread_exact(
        &std::fs::File::open(&path).expect("invariant: golden"),
        &mut bytes,
        header.data_start + entry.data_offsets[0] as u64,
    )
    .expect("invariant: lecture input_ids");
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().expect("invariant: 8 bytes")) as usize)
        .collect()
}

/// KL(p‖q) in f64 between two logit vectors.
fn kl_logits(p: &[f32], q: &[f32]) -> f64 {
    let log_softmax = |x: &[f32]| -> Vec<f64> {
        let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = x.iter().map(|&v| (f64::from(v) - max).exp()).sum();
        x.iter().map(|&v| f64::from(v) - max - sum.ln()).collect()
    };
    let (lp, lq) = (log_softmax(p), log_softmax(q));
    lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum()
}

/// Mode of a resident N2 pass.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RoutingMode {
    /// Routing and selection of the GPU itself.
    Native,
    /// Like `Native`, plus a wrong QSA block forced at `(token, layer)`
    /// (power of the re-anchored oracle).
    NativeQsaMutation(usize, usize),
    /// CPU experts forced at the points with a probability margin ≤ threshold;
    /// GPU's own QSA selection.
    Forced(f32),
    /// Like `Forced`, plus a wrong expert forced at `(token, layer)`.
    Mutation(usize, usize, f32),
}

/// GPU QSA selection of a layer: retained blocks, scores, native blocks.
type GpuQsa = (Vec<usize>, Vec<f32>);

/// Measurements of one token.
struct TokenReport {
    /// Relative error per layer (NaN if an output is not finite).
    layer_errors: Vec<f64>,
    kl: f64,
    /// `(CPU argmax, GPU argmax, oracle probability gap)` if they differ.
    swap: Option<(usize, usize, f64)>,
    /// Experts routed by the GPU `[layer]`, sorted.
    routing: Vec<Vec<usize>>,
    /// Points `(layer)` forced for this token.
    imposed: Vec<usize>,
    /// QSA blocks retained by the GPU and scores of its indexer `[layer]`
    /// (sparse regime only).
    /// `(retained blocks, scores, native blocks before forcing)`.
    qsa: Vec<Option<GpuQsa>>,
    /// Native passes: `(QSA layer, GPU input, GPU output)`.
    anchors: Vec<(usize, Vec<f32>, Vec<f32>)>,
}

/// Blocks retained at token `t` of a QSA trace in the sparse regime.
fn trace_blocks(
    trace: &crate::qwen4_exp::QsaTrace,
    t: usize,
    keep: usize,
    compress: usize,
) -> Option<Vec<usize>> {
    (trace.scores[t].len() > keep).then(|| {
        trace.selected[t][..keep * compress]
            .chunks_exact(compress)
            .map(|c| c[0] / compress)
            .collect()
    })
}

/// Score of the last retained block (QSA top-k threshold) and margin relative to the
/// first discarded block: `(s_keep − s_keep+1) / max(|s_keep|, 1)`.
fn row_threshold(row: &[f32], keep: usize) -> Option<(f32, f32)> {
    if row.len() <= keep {
        return None;
    }
    let mut sorted = row.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let threshold = sorted[keep - 1];
    Some((
        threshold,
        (threshold - sorted[keep]) / threshold.abs().max(1.0),
    ))
}

/// True if `gpu` differs from `want` only by blocks whose `row` score
/// is at `tie` (relative to `max(|threshold|, 1)`) of the threshold.
fn swap_justified(row: &[f32], want: &[usize], gpu: &[usize], keep: usize, tie: f32) -> bool {
    let Some((threshold, _)) = row_threshold(row, keep) else {
        return false;
    };
    // Well-formed GPU selection: `keep` distinct, sorted, complete blocks.
    // Otherwise a duplicate (`[0, 0]` against `[0, 1]` with zero scores) would pass.
    if gpu.len() != keep
        || gpu.windows(2).any(|w| w[0] >= w[1])
        || gpu.last().is_some_and(|&b| b >= row.len())
    {
        return false;
    }
    gpu.iter()
        .filter(|b| !want.contains(b))
        .chain(want.iter().filter(|b| !gpu.contains(b)))
        .all(|&b| b < row.len() && (row[b] - threshold).abs() <= tie * threshold.abs().max(1.0))
}

/// Max gap of the GPU scores to the `want` scores, in the unit of the QSA margins:
/// `max_b |g_b − w_b| / max(|threshold|, 1)` (NaN if lengths or values
/// are inconsistent).
fn score_error(gpu: &[f32], want: &[f32], keep: usize) -> f64 {
    let Some((threshold, _)) = row_threshold(want, keep) else {
        // Dense CPU: the GPU must not have sparse scores.
        return if gpu.is_empty() { 0.0 } else { f64::NAN };
    };
    if gpu.len() != want.len() {
        return f64::NAN;
    }
    let scale = f64::from(threshold.abs().max(1.0));
    gpu.iter()
        .zip(want)
        .map(|(g, w)| f64::from((g - w).abs()) / scale)
        .fold(0.0, nan_max)
}

/// Blocks retained by the CPU at token `t` of a QSA layer in the sparse regime.
fn cpu_blocks(cpu: &CpuChain, layer: usize, t: usize) -> Option<Vec<usize>> {
    trace_blocks(cpu.qsa[layer].as_ref()?, t, cpu.keep, cpu.compress)
}

/// QSA threshold and relative margin of the CPU at token `t` ([`row_threshold`]).
fn qsa_threshold(cpu: &CpuChain, layer: usize, t: usize) -> Option<(f32, f32)> {
    row_threshold(&cpu.qsa[layer].as_ref()?.scores[t], cpu.keep)
}

/// [`swap_justified`] on the CPU chain.
fn qsa_swap_justified(cpu: &CpuChain, layer: usize, t: usize, gpu: &[usize], tie: f32) -> bool {
    let (Some(want), Some(trace)) = (cpu_blocks(cpu, layer, t), cpu.qsa[layer].as_ref()) else {
        return false;
    };
    swap_justified(&trace.scores[t], &want, gpu, cpu.keep, tie)
}

/// CPU reference of a sequence.
struct CpuChain {
    layers: Vec<crate::Tensor>,
    logits: crate::Tensor,
    /// Routed experts `[layer][token]`, sorted.
    routing: Vec<Vec<Vec<usize>>>,
    /// Probability margin at the top-k threshold `[layer][token]`.
    margins: Vec<Vec<f32>>,
    /// `(k-th, (k+1)-th)` experts `[layer][token]`.
    boundary: Vec<Vec<(usize, usize)>>,
    /// QSA trace (retained tokens, block scores) of the QSA layers.
    qsa: Vec<Option<crate::qwen4_exp::QsaTrace>>,
    /// Blocks retained in the sparse regime (`budget / compress`).
    keep: usize,
    compress: usize,
    width: usize,
    vocab: usize,
}

/// Probability margin thresholds tried, from strictest to widest.
const TIE_THRESHOLDS: [f32; 3] = [1.0e-7, 1.0e-6, 1.0e-5];
/// Maximum margin allowed for the first native flip.
const NATIVE_FIRST_TIE: f32 = 1.0e-6;

/// Relative error, NaN if one of the inputs is not finite.
fn finite_relative_error(got: &[f32], want: &[f32]) -> f64 {
    if got.len() != want.len() || got.iter().chain(want).any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    relative_error(got, want).0
}

/// True if `value` is finite and ≤ `limit` (NaN and infinities refused).
fn within<T: Into<f64>>(value: T, limit: f64) -> bool {
    let value = value.into();
    value.is_finite() && value <= limit
}

/// Maximum that propagates NaN (`f64::max` would ignore it).
fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

fn run_resident_pass(
    dir: &std::path::Path,
    ids: &[usize],
    cpu: &CpuChain,
    mode: RoutingMode,
    steps: usize,
) -> Vec<TokenReport> {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let guard = crate::MemoryGuard::process();
    let mut session = FlashNextSession::open(
        Qwen4ExpCheckpoint::open(dir).expect("invariant: checkpoint"),
        ids.len(),
        Some(&guard),
    )
    .expect("invariant: resident session");
    let layers = cpu.layers.len();
    let (width, vocab) = (cpu.width, cpu.vocab);
    let mut reports = Vec::with_capacity(steps);
    for (t, &token) in ids.iter().enumerate().take(steps) {
        let threshold = match mode {
            RoutingMode::Native | RoutingMode::NativeQsaMutation(..) => None,
            RoutingMode::Forced(th) | RoutingMode::Mutation(_, _, th) => Some(th),
        };
        session.forced_routing = (0..layers)
            .map(|layer| {
                let set = &cpu.routing[layer][t];
                if matches!(mode, RoutingMode::Mutation(mt, ml, _) if (mt, ml) == (t, layer)) {
                    // A retained expert replaced by the first non-retained expert.
                    let outsider = (0..)
                        .find(|e| !set.contains(e))
                        .expect("invariant: free expert");
                    let mut wrong: Vec<u32> = set.iter().map(|&e| e as u32).collect();
                    wrong[0] = outsider as u32;
                    Some(wrong)
                } else if threshold.is_some_and(|th| cpu.margins[layer][t] <= th) {
                    Some(set.iter().map(|&e| e as u32).collect())
                } else {
                    None
                }
            })
            .collect();
        let imposed = (0..layers)
            .filter(|&l| session.forced_routing[l].is_some())
            .collect();
        session.forced_selection = (0..layers)
            .map(|layer| {
                if !matches!(mode, RoutingMode::NativeQsaMutation(mt, ml) if (mt, ml) == (t, layer))
                {
                    return None;
                }
                // A retained block replaced by the first discarded full block.
                let blocks = cpu_blocks(cpu, layer, t)?;
                let outsider = (0..).find(|b| !blocks.contains(b))?;
                let mut wrong: Vec<u32> = blocks.iter().map(|&b| b as u32).collect();
                wrong[0] = outsider as u32;
                wrong.sort_unstable();
                Some(wrong)
            })
            .collect();
        let out = session
            .step(token, true, true)
            .expect("invariant: resident step");
        let got_layers = out.layers.expect("invariant: residuals");
        // Native passes: input (GPU output of the previous layer) and
        // output of each QSA layer, for the re-anchored oracle.
        // Layer 0 is not QSA (checked by the caller): its input
        // would be the embedding. In mutation, only the mutated layer is kept.
        let anchors = match mode {
            RoutingMode::Native | RoutingMode::NativeQsaMutation(..) => (1..layers)
                .filter(|&l| cpu.qsa[l].is_some())
                .filter(|&l| !matches!(mode, RoutingMode::NativeQsaMutation(_, ml) if ml != l))
                .map(|l| (l, got_layers[l - 1].clone(), got_layers[l].clone()))
                .collect(),
            _ => Vec::new(),
        };
        let layer_errors = got_layers
            .iter()
            .enumerate()
            .map(|(index, got)| {
                finite_relative_error(got, &cpu.layers[index].data()[t * width..(t + 1) * width])
            })
            .collect();
        let got = out.logits.expect("invariant: logits");
        let want = &cpu.logits.data()[t * vocab..(t + 1) * vocab];
        let kl = if got.iter().all(|v| v.is_finite()) {
            kl_logits(want, &got)
        } else {
            f64::NAN
        };
        let cpu_top = want
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .map(|(i, _)| i)
            .expect("invariant: non-empty vocabulary");
        let gpu_top = out.argmax as usize;
        let swap = (gpu_top != cpu_top).then(|| {
            let max = want[cpu_top];
            let sum: f64 = want.iter().map(|&v| f64::from(v - max).exp()).sum();
            (
                cpu_top,
                gpu_top,
                (1.0 - f64::from(want[gpu_top] - max).exp()) / sum,
            )
        });
        let routing = out
            .routing
            .expect("invariant: GPU routing")
            .into_iter()
            .map(|set| {
                let mut set: Vec<usize> = set.into_iter().map(|e| e as usize).collect();
                set.sort_unstable();
                set
            })
            .collect();
        let qsa = out
            .qsa
            .expect("invariant: QSA GPU")
            .into_iter()
            .map(|entry| {
                entry.map(|(blocks, scores)| {
                    let sorted = |v: Vec<u32>| {
                        let mut v: Vec<usize> = v.into_iter().map(|b| b as usize).collect();
                        v.sort_unstable();
                        v
                    };
                    (sorted(blocks), scores)
                })
            })
            .collect::<Vec<_>>();
        reports.push(TokenReport {
            layer_errors,
            kl,
            swap,
            routing,
            imposed,
            qsa,
            anchors,
        });
    }
    reports
}

/// Threshold of the re-anchored oracle: routing near-ties and indexer
/// score gap, in the unit of the margins. GPU and CPU scores, on the same
/// inputs, differ by the f32 accumulation order (u8 qmv over 2560, then
/// 4 heads × d128): 8.1e-6 measured at most.
const ANCHORED_TIE: f32 = 1.0e-5;
/// Justification of selection swaps: an error ε per score can
/// swap blocks within 2ε of the threshold.
const ANCHORED_SWAP_TIE: f32 = 2.0 * ANCHORED_TIE;
/// Relative gap allowed on the output of a re-anchored QSA layer. Layer 0,
/// on identical inputs, already deviates by 1.1e-5 (N2 of step 4): 1e-5
/// would be below the kernel noise, 1e-4 stays ten times under the end-to-end
/// gate (1e-3). A numerical mutation of 2e-4 must make it fail.
const ANCHORED_OUTPUT_TOL: f64 = 1.0e-4;

/// Outcome of the re-anchored oracle on a QSA layer.
#[derive(Debug)]
struct AnchoredLayer {
    layer: usize,
    /// Max gap of the GPU/CPU scores ([`score_error`]).
    score_error: f64,
    /// Different selections, of which unjustified at [`ANCHORED_TIE`].
    selection_swaps: usize,
    selection_unjustified: usize,
    /// Different routings, of which unjustified (margin > threshold or a swap
    /// other than the pair at the threshold).
    routing_swaps: usize,
    routing_unjustified: usize,
    /// Max relative gap of the output (NaN if not finite).
    output_error: f64,
}

impl AnchoredLayer {
    fn green(&self) -> bool {
        within(self.score_error, f64::from(ANCHORED_TIE))
            && self.selection_unjustified == 0
            && self.routing_unjustified == 0
            && within(self.output_error, ANCHORED_OUTPUT_TOL)
    }
}

/// Re-anchored local oracle: each CPU QSA layer restarts, over the whole
/// sequence, from the GPU inputs of the native pass (`anchors`), with GPU selection and
/// routing forced. The CPU's own choices (natural trace and routing)
/// justify those of the GPU; the output compares the kernels alone, with no accumulated
/// drift.
fn anchored_qsa_layers(
    reference: &crate::qwen4_exp::Qwen4ExpReference,
    ids: &[usize],
    reports: &[TokenReport],
    keep: usize,
    compress: usize,
    only: Option<usize>,
) -> Vec<AnchoredLayer> {
    let tokens = reports.len();
    let Some(first) = reports.first() else {
        return Vec::new();
    };
    let layers: Vec<usize> = first
        .anchors
        .iter()
        .map(|a| a.0)
        .filter(|&l| only.is_none_or(|o| o == l))
        .collect();
    let mut summary = Vec::new();
    for &layer in &layers {
        let slot = first
            .anchors
            .iter()
            .position(|a| a.0 == layer)
            .expect("invariant: layer anchor");
        let width = first.anchors[slot].1.len();
        let input: Vec<f32> = reports
            .iter()
            .flat_map(|r| r.anchors[slot].1.iter().copied())
            .collect();
        let input = crate::Tensor::from_vec(vec![tokens, width], input)
            .expect("invariant: re-anchored inputs");
        // GPU selection actually used: retained blocks then tail in
        // sparse regime, all visible tokens in dense regime.
        let selection: Vec<Vec<usize>> = reports
            .iter()
            .enumerate()
            .map(|(t, r)| match &r.qsa[layer] {
                Some((blocks, _)) => {
                    let complete = (t + 1) / compress;
                    blocks
                        .iter()
                        .flat_map(|&b| b * compress..(b + 1) * compress)
                        .chain(complete * compress..=t)
                        .collect()
                }
                None => (0..=t).collect(),
            })
            .collect();
        let routing: Vec<Option<Vec<usize>>> = reports
            .iter()
            .map(|r| Some(r.routing[layer].clone()))
            .collect();
        let out = reference
            .layer_forced(
                layer,
                &input,
                &ids[..tokens],
                Some(&selection),
                Some(&routing),
            )
            .expect("invariant: re-anchored CPU layer");
        let trace = out.qsa.as_ref().expect("invariant: trace QSA");
        let mut entry = AnchoredLayer {
            layer,
            score_error: 0.0,
            selection_swaps: 0,
            selection_unjustified: 0,
            routing_swaps: 0,
            routing_unjustified: 0,
            output_error: 0.0,
        };
        for (t, r) in reports.iter().enumerate() {
            let gpu_routing = &r.routing[layer];
            if *gpu_routing != out.routing[t] {
                entry.routing_swaps += 1;
                let (kth, next) = out.routing_boundary[t];
                let pair_only = gpu_routing
                    .iter()
                    .filter(|e| !out.routing[t].contains(e))
                    .eq([&next])
                    && out.routing[t]
                        .iter()
                        .filter(|e| !gpu_routing.contains(e))
                        .eq([&kth]);
                if !(pair_only && out.routing_margins[t] <= ANCHORED_TIE) {
                    entry.routing_unjustified += 1;
                }
            }
            if let Some((blocks, scores)) = &r.qsa[layer] {
                entry.score_error = nan_max(
                    entry.score_error,
                    score_error(scores, &trace.scores[t], keep),
                );
                let want = trace_blocks(trace, t, keep, compress).unwrap_or_default();
                if *blocks != want {
                    entry.selection_swaps += 1;
                    if !swap_justified(&trace.scores[t], &want, blocks, keep, ANCHORED_SWAP_TIE) {
                        entry.selection_unjustified += 1;
                    }
                }
            } else if trace.scores[t].len() > keep {
                // Sparse regime on the CPU side without GPU capture: inconsistency.
                entry.selection_unjustified += 1;
            }
            let row = &out.hidden.data()[t * width..(t + 1) * width];
            entry.output_error = nan_max(
                entry.output_error,
                finite_relative_error(&r.anchors[slot].2, row),
            );
        }
        eprintln!("re-anchored, layer {}: {entry:?}", entry.layer);
        summary.push(entry);
    }
    summary
}

/// Summary of a pass over a prefix.
struct Summary {
    /// NaN if a value is not finite.
    worst: f64,
    kl: f64,
    /// `(token, CPU argmax, GPU argmax, probability gap)`.
    swaps: Vec<(usize, usize, usize, f64)>,
    bad: usize,
    first: Option<(usize, usize, f64)>,
    /// Non-forced points where the GPU routes differently from the CPU.
    routing_mismatches: usize,
    /// Non-forced QSA points where the GPU retains other blocks than the CPU.
    qsa_mismatches: usize,
}

/// QSA points where the GPU retains other blocks than the CPU:
/// `(token, layer, CPU margin at the threshold)`.
fn qsa_mismatch_points(reports: &[TokenReport], cpu: &CpuChain) -> Vec<(usize, usize, f32)> {
    reports
        .iter()
        .enumerate()
        .flat_map(|(t, r)| {
            (0..r.qsa.len())
                .filter(move |&l| {
                    r.qsa[l].as_ref().map(|(b, _)| b) != cpu_blocks(cpu, l, t).as_ref()
                })
                .map(move |l| (t, l, qsa_threshold(cpu, l, t).map_or(f32::NAN, |(_, m)| m)))
        })
        .collect()
}

/// Summary of a pass over the prefix `[0, prefix)`.
fn summarize(reports: &[TokenReport], cpu: &CpuChain, prefix: usize) -> Summary {
    let reports = &reports[..prefix.min(reports.len())];
    let worst = reports
        .iter()
        .flat_map(|r| r.layer_errors.iter().copied())
        .fold(0.0_f64, nan_max);
    let kl = reports.iter().map(|r| r.kl).fold(0.0_f64, nan_max);
    let swaps = reports
        .iter()
        .enumerate()
        .filter_map(|(t, r)| r.swap.map(|(a, b, gap)| (t, a, b, gap)))
        .collect();
    let bad: Vec<(usize, usize, f64)> = reports
        .iter()
        .enumerate()
        .filter_map(|(t, r)| {
            r.layer_errors
                .iter()
                .position(|&e| !within(e, 1.0e-3))
                .map(|layer| (t, layer, r.layer_errors[layer]))
        })
        .collect();
    let routing_mismatches = reports
        .iter()
        .enumerate()
        .map(|(t, r)| {
            (0..r.routing.len())
                .filter(|&l| !r.imposed.contains(&l) && r.routing[l] != cpu.routing[l][t])
                .count()
        })
        .sum();
    let qsa_mismatches = qsa_mismatch_points(reports, cpu).len();
    Summary {
        worst,
        kl,
        swaps,
        bad: bad.len(),
        first: bad.first().copied(),
        routing_mismatches,
        qsa_mismatches,
    }
}

/// Gate of a forced pass: gap ≤ 1e-3, KL ≤ 1e-3, finite values,
/// identical argmax except near-ties (≤ 1e-5), identical routing at the
/// non-forced points. Evaluated on the dense regime, where the QSA clause is true by
/// construction: it keeps the gate honest if a sparse prefix entered it.
fn forced_gate_green(summary: &Summary) -> bool {
    within(summary.worst, 1.0e-3)
        && within(summary.kl, 1.0e-3)
        && summary.swaps.iter().all(|s| within(s.3, 1.0e-5))
        && summary.routing_mismatches == 0
        && summary.qsa_mismatches == 0
}

/// Check of the native pass: up to the first routing flip
/// `(t₀, l₀)`, gap ≤ 1e-3 (finite) and identical argmax; the flip falls on
/// a probability margin ≤ [`NATIVE_FIRST_TIE`] and only swaps the pair
/// at the threshold (CPU k-th ↔ (k+1)-th expert). Returns `(t₀, l₀, margin)`.
fn native_check(
    reports: &[TokenReport],
    cpu: &CpuChain,
) -> std::result::Result<Option<(usize, usize, f32)>, String> {
    // First divergence: QSA selection (computed before the layer MoE)
    // or routing, in (token, layer) order.
    let qsa_diff = |t: usize, r: &TokenReport, l: usize| {
        r.qsa[l].as_ref().map(|(b, _)| b) != cpu_blocks(cpu, l, t).as_ref()
    };
    let first = reports.iter().enumerate().find_map(|(t, r)| {
        (0..r.routing.len())
            .find(|&l| qsa_diff(t, r, l) || r.routing[l] != cpu.routing[l][t])
            .map(|l| (t, l))
    });
    let (end_token, end_layer) = first.unwrap_or((reports.len(), 0));
    for (t, r) in reports.iter().enumerate().take(end_token + 1) {
        let layers = if t == end_token {
            end_layer
        } else {
            r.layer_errors.len()
        };
        if let Some(l) = (0..layers).find(|&l| !within(r.layer_errors[l], 1.0e-3)) {
            return Err(format!(
                "gap {:.2e} at token {t}, layer {l}, before the first flip",
                r.layer_errors[l]
            ));
        }
        if t < end_token && r.swap.is_some() {
            return Err(format!(
                "different argmax at token {t}, before the first flip"
            ));
        }
    }
    let Some((t, l)) = first else {
        return Ok(None);
    };
    if qsa_diff(t, &reports[t], l) {
        let gpu = reports[t].qsa[l]
            .as_ref()
            .map(|(b, _)| b.clone())
            .unwrap_or_default();
        if !qsa_swap_justified(cpu, l, t, &gpu, NATIVE_FIRST_TIE) {
            return Err(format!(
                "first QSA divergence (token {t}, layer {l}) outside near-ties"
            ));
        }
        let (_, margin) = qsa_threshold(cpu, l, t).unwrap_or((0.0, f32::NAN));
        return Ok(Some((t, l, margin)));
    }
    let margin = cpu.margins[l][t];
    if !within(margin, f64::from(NATIVE_FIRST_TIE)) {
        return Err(format!(
            "first flip (token {t}, layer {l}) at margin {margin:.2e}"
        ));
    }
    let (kth, next) = cpu.boundary[l][t];
    let mut expected: Vec<usize> = cpu.routing[l][t]
        .iter()
        .map(|&e| if e == kth { next } else { e })
        .collect();
    expected.sort_unstable();
    if reports[t].routing[l] != expected {
        return Err(format!(
            "flip (token {t}, layer {l}) outside the pair at the threshold: GPU {:?}, CPU {:?}",
            reports[t].routing[l], cpu.routing[l][t]
        ));
    }
    Ok(Some((t, l, margin)))
}

/// True if all outputs and metrics of a pass are finite.
fn all_finite(reports: &[TokenReport]) -> bool {
    reports
        .iter()
        .all(|r| r.kl.is_finite() && r.layer_errors.iter().all(|e| e.is_finite()))
}

/// All routing flips of a pass: `(token, layer, pair at the
/// threshold?, CPU margin)`.
fn routing_swaps(reports: &[TokenReport], cpu: &CpuChain) -> Vec<(usize, usize, bool, f32)> {
    let mut out = Vec::new();
    for (t, r) in reports.iter().enumerate() {
        for l in 0..r.routing.len() {
            if r.routing[l] != cpu.routing[l][t] {
                let (kth, next) = cpu.boundary[l][t];
                let mut pair: Vec<usize> = cpu.routing[l][t]
                    .iter()
                    .map(|&e| if e == kth { next } else { e })
                    .collect();
                pair.sort_unstable();
                out.push((t, l, r.routing[l] == pair, cpu.margins[l][t]));
            }
        }
    }
    out
}

/// The gate rejects NaN and a late gap, which `f64::max` would have masked.
#[test]
fn n2_gate_refuses_late_nan_and_native_check_refuses_early_drift() {
    let cpu = CpuChain {
        layers: vec![crate::Tensor::from_vec(vec![1], vec![0.0]).expect("invariant: tensor")],
        logits: crate::Tensor::from_vec(vec![1], vec![0.0]).expect("invariant: tensor"),
        routing: vec![vec![vec![1, 2]; 4]],
        margins: vec![vec![1.0; 4]],
        boundary: vec![vec![(2, 3); 4]],
        qsa: vec![None],
        keep: 512,
        compress: 4,
        width: 1,
        vocab: 1,
    };
    let report = |err: f64, kl: f64| TokenReport {
        layer_errors: vec![err],
        kl,
        swap: None,
        routing: vec![vec![1, 2]],
        imposed: Vec::new(),
        qsa: vec![None],
        anchors: Vec::new(),
    };
    let clean: Vec<TokenReport> = (0..4).map(|_| report(1.0e-6, 1.0e-9)).collect();
    assert!(forced_gate_green(&summarize(&clean, &cpu, 4)));
    let mut late_nan: Vec<TokenReport> = (0..3).map(|_| report(1.0e-6, 1.0e-9)).collect();
    late_nan.push(report(f64::NAN, 1.0e-9));
    assert!(
        !forced_gate_green(&summarize(&late_nan, &cpu, 4)),
        "NaN gap accepted"
    );
    let mut late_kl: Vec<TokenReport> = (0..3).map(|_| report(1.0e-6, 1.0e-9)).collect();
    late_kl.push(report(1.0e-6, f64::NAN));
    assert!(
        !forced_gate_green(&summarize(&late_kl, &cpu, 4)),
        "NaN KL accepted"
    );
    assert!(
        native_check(&late_nan, &cpu).is_err(),
        "native NaN accepted"
    );
    assert!(all_finite(&clean) && !all_finite(&late_nan) && !all_finite(&late_kl));
    let mut wrong = (0..4).map(|_| report(1.0e-6, 1.0e-9)).collect::<Vec<_>>();
    wrong[2].routing[0] = vec![1, 9];
    assert!(
        native_check(&wrong, &cpu).is_err(),
        "flip at a clear margin accepted"
    );
}

/// Resident N2: GPU decode token by token (teacher forcing on the golden
/// text) against the uncached f32 CPU reference. Length:
/// `SARAGOSSA_QWEN4EXP_TOKENS` (4096 by default, sparse QSA regime beyond
/// 2051).
///
/// - Native pass checked up to the first flip ([`native_check`]).
/// - Re-anchored oracle, strict gate ([`anchored_qsa_layers`]): each CPU
///   QSA layer restarts from the GPU inputs of the native pass; selection
///   and numerical mutations.
/// - End to end, CPU experts forced at the near-ties, GPU's own QSA
///   selection: dense regime green at the strictest threshold of
///   [`TIE_THRESHOLDS`] ([`forced_gate_green`]), no different argmax at
///   threshold 1e-6 over the whole sequence; drift published without a gate beyond.
/// - Routing mutations: a wrong expert forced at a clear margin makes
///   the dense regime gate fail.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4EXP_GOLDEN"]
fn n2_resident_decode_matches_cpu_reference() {
    use crate::qwen4_exp::Qwen4ExpReference;
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let Some(golden) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN") else {
        return;
    };
    let tokens: usize = std::env::var("SARAGOSSA_QWEN4EXP_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let ids: Vec<usize> = n2_input_ids(std::path::Path::new(&golden))[..tokens].to_vec();

    let started = std::time::Instant::now();
    let reference =
        Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"));
    let config = &reference.checkpoint().config;
    let mut h = reference.embed(&ids).expect("invariant: embedding");
    let (mut layers, mut routing, mut margins, mut boundary, mut qsa) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for index in 0..config.layer_kinds.len() {
        let out = reference
            .layer(index, &h, &ids)
            .expect("invariant: CPU layer");
        h = out.hidden;
        layers.push(h.clone());
        routing.push(out.routing);
        margins.push(out.routing_margins);
        boundary.push(out.routing_boundary);
        qsa.push(out.qsa);
    }
    let cpu = CpuChain {
        logits: reference
            .logits(&reference.final_mixer(&h).expect("invariant: mixer"))
            .expect("invariant: logits CPU"),
        width: config.hc_width(),
        vocab: config.vocab,
        layers,
        routing,
        margins,
        boundary,
        qsa,
        keep: config.indexer_budget / config.indexer_compress,
        compress: config.indexer_compress,
    };
    assert!(
        cpu.logits.data().iter().all(|v| v.is_finite()),
        "logits CPU non finis"
    );
    eprintln!(
        "CPU reference: {tokens} tokens in {:.0} s",
        started.elapsed().as_secs_f64()
    );
    for th in TIE_THRESHOLDS {
        let n = cpu.margins.iter().flatten().filter(|&&m| m <= th).count();
        eprintln!(
            "probability margin points ≤ {th:.0e}: {n} of {}",
            tokens * cpu.layers.len()
        );
    }

    let mut prefixes: Vec<usize> = [64, 256, tokens]
        .into_iter()
        .filter(|&p| p <= tokens)
        .collect();
    prefixes.dedup();
    assert!(
        cpu.qsa[0].is_none(),
        "layer 0 QSA: input cannot be anchored"
    );
    // Step 5 is validated in the sparse regime: at least one step beyond 2051.
    assert!(
        tokens > dense_max_visible(cpu.keep * cpu.compress, cpu.compress),
        "N2 without a sparse step: SARAGOSSA_QWEN4EXP_TOKENS = {tokens}"
    );
    let native = run_resident_pass(&dir, &ids, &cpu, RoutingMode::Native, tokens);
    let native_first = native_check(&native, &cpu);
    // QSA points by margin relative to the top-512 threshold.
    for th in TIE_THRESHOLDS {
        let n = (0..tokens)
            .flat_map(|t| (0..cpu.layers.len()).map(move |l| (t, l)))
            .filter(|&(t, l)| qsa_threshold(&cpu, l, t).is_some_and(|(_, m)| m <= th))
            .count();
        eprintln!("QSA points with relative margin ≤ {th:.0e}: {n}");
    }
    // The whole native sequence: finite outputs and metrics.
    let native_finite = all_finite(&native);
    let swaps = routing_swaps(&native, &cpu);
    eprintln!(
        "native: first flip {native_first:?}; flips {} (pair at the threshold: {}), first 10 {:?}",
        swaps.len(),
        swaps.iter().filter(|s| s.2).count(),
        &swaps[..swaps.len().min(10)]
    );
    for &prefix in &prefixes {
        let s = summarize(&native, &cpu, prefix);
        eprintln!(
            "native  {prefix:4}: max gap {:.2e}, max KL {:.2e}, argmax ≠ {}, tokens > 1e-3: {}, first {:?}",
            s.worst, s.kl, s.swaps.len(), s.bad, s.first
        );
    }
    // Re-anchored local oracle (strict gate): each CPU QSA layer restarts from
    // the GPU inputs of the native pass, with no accumulated drift.
    let anchored = anchored_qsa_layers(&reference, &ids, &native, cpu.keep, cpu.compress, None);
    let anchored_green = !anchored.is_empty() && anchored.iter().all(AnchoredLayer::green);
    drop(native);

    // End to end: CPU experts forced at the near-ties, GPU's own QSA
    // selection. Beyond the dense regime, the score drift (1e-3 at 4k,
    // as between CPU and torch) makes a strict QSA forcing meaningless:
    // the selection there is a published check, the strict gate is
    // the re-anchored oracle. Gates: dense regime as in step 4 (strictest
    // routing threshold that keeps it green), and no different argmax
    // over the whole sequence at routing threshold 1e-6.
    let sparse_start = dense_max_visible(cpu.keep * cpu.compress, cpu.compress).min(tokens);
    let dense_prefixes: Vec<usize> = prefixes.iter().map(|&p| p.min(sparse_start)).collect();
    let mut chosen = None;
    let mut argmax_at_1e6 = None;
    for th in TIE_THRESHOLDS {
        let forced = run_resident_pass(&dir, &ids, &cpu, RoutingMode::Forced(th), tokens);
        let dense_green = dense_prefixes
            .iter()
            .all(|&p| forced_gate_green(&summarize(&forced, &cpu, p)));
        let s = summarize(&forced, &cpu, tokens);
        let mut score_drift = 0.0_f64;
        for (t, r) in forced.iter().enumerate() {
            for (l, entry) in r.qsa.iter().enumerate() {
                if let (Some((_, gpu)), Some(trace)) = (entry, cpu.qsa[l].as_ref()) {
                    score_drift =
                        nan_max(score_drift, score_error(gpu, &trace.scores[t], cpu.keep));
                }
            }
        }
        let imposed: usize = forced.iter().map(|r| r.imposed.len()).sum();
        let mismatches = qsa_mismatch_points(&forced, &cpu);
        eprintln!(
            "forced ≤ {th:.0e}: dense regime (prefixes {dense_prefixes:?}) {}, \
             {tokens} tokens: max gap {:.2e}, max KL {:.2e}, argmax ≠ {:?}, first {:?}, \
             forced routing {imposed} points of {} ({:.2} %), routing ≠ outside forcing {}, \
             QSA selections ≠ {} (first 10 {:?}), score drift {score_drift:.2e}",
            if dense_green { "vert" } else { "rouge" },
            s.worst,
            s.kl,
            s.swaps,
            s.first,
            tokens * cpu.layers.len(),
            100.0 * imposed as f64 / (tokens * cpu.layers.len()) as f64,
            s.routing_mismatches,
            mismatches.len(),
            &mismatches[..mismatches.len().min(10)]
        );
        let by_layer: Vec<String> = (0..cpu.layers.len())
            .map(|l| {
                format!(
                    "{:.1e}",
                    forced.iter().map(|r| r.layer_errors[l]).fold(0.0, nan_max)
                )
            })
            .collect();
        eprintln!(
            "forced ≤ {th:.0e}, max gap per layer: {}",
            by_layer.join(" ")
        );
        if th == 1.0e-6 {
            argmax_at_1e6 = Some((s.swaps.clone(), all_finite(&forced)));
        }
        if dense_green && chosen.is_none() {
            chosen = Some(th);
        }
    }
    eprintln!("routing threshold kept (dense regime): {chosen:?}");
    let threshold = chosen.unwrap_or(TIE_THRESHOLDS[TIE_THRESHOLDS.len() - 1]);

    // Mutations: a wrong expert forced at the point of largest CPU margin,
    // early (tokens 8 to 63) then late (64 tokens after the first native
    // flip), in the pass forced at the kept threshold.
    let after = native_first
        .as_ref()
        .ok()
        .and_then(|f| f.map(|(t, _, _)| t + 1))
        .unwrap_or(8);
    for (label, range) in [
        ("early", 8..tokens.min(64)),
        ("late", after..sparse_start.min(after + 64)),
    ] {
        let Some((token, layer)) = range
            .flat_map(|t| (0..cpu.margins.len()).map(move |l| (t, l)))
            .max_by(|a, b| cpu.margins[a.1][a.0].total_cmp(&cpu.margins[b.1][b.0]))
        else {
            eprintln!("mutation {label} not run: empty range in dense regime");
            continue;
        };
        let steps = (token + 8).min(sparse_start);
        let mutated = run_resident_pass(
            &dir,
            &ids,
            &cpu,
            RoutingMode::Mutation(token, layer, threshold),
            steps,
        );
        let s = summarize(&mutated, &cpu, steps);
        eprintln!(
            "mutation (token {token}, layer {layer}, margin {:.2e}): max gap {:.2e}, max KL {:.2e}, first {:?}",
            cpu.margins[layer][token], s.worst, s.kl, s.first
        );
        assert!(
            !forced_gate_green(&s),
            "mutation at token {token} not detected by the gate"
        );
    }
    // Power of the re-anchored oracle: a wrong block forced in the native pass,
    // at the last token and on the QSA layer of largest margin, must
    // make it fail.
    if tokens > sparse_start {
        let token = tokens - 1;
        let layer = (0..cpu.layers.len())
            .filter_map(|l| qsa_threshold(&cpu, l, token).map(|(_, m)| (l, m)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(l, _)| l)
            .expect("invariant: a QSA layer in sparse regime");
        let mut mutated = run_resident_pass(
            &dir,
            &ids,
            &cpu,
            RoutingMode::NativeQsaMutation(token, layer),
            tokens,
        );
        let check = anchored_qsa_layers(
            &reference,
            &ids,
            &mutated,
            cpu.keep,
            cpu.compress,
            Some(layer),
        );
        // Numerical mutation: the GPU output of the previous token, on this
        // layer, is scaled by 1 + 2e-4 (selections intact before
        // `token`); only the output gate must fail.
        let mut scaled: Vec<TokenReport> = mutated.drain(..token).collect();
        for v in &mut scaled[token - 1].anchors[0].2 {
            *v *= 1.0 + 2.0e-4;
        }
        let numeric = anchored_qsa_layers(
            &reference,
            &ids,
            &scaled,
            cpu.keep,
            cpu.compress,
            Some(layer),
        );
        assert!(
            numeric
                .iter()
                .any(|c| !within(c.output_error, ANCHORED_OUTPUT_TOL)
                    && c.selection_unjustified == 0
                    && c.routing_unjustified == 0),
            "numerical mutation not detected by the re-anchored oracle: {numeric:?}"
        );
        // Red through the selection branch, the rest green: it is the
        // mutation that is seen, not a harness failure.
        assert!(
            check.iter().any(|c| c.selection_unjustified > 0
                && within(c.score_error, f64::from(ANCHORED_TIE))
                && within(c.output_error, ANCHORED_OUTPUT_TOL)),
            "QSA mutation (token {token}, layer {layer}) not detected by the re-anchored oracle: {check:?}"
        );
    }
    assert!(anchored_green, "re-anchored oracle red: {anchored:?}");
    assert!(chosen.is_some(), "dense regime red at every threshold");
    let (swaps, finite) = argmax_at_1e6.expect("invariant: pass at 1e-6");
    assert!(
        swaps.is_empty() && finite,
        "different argmax at routing threshold 1e-6: {swaps:?}"
    );
    native_first.unwrap_or_else(|e| panic!("native pass: {e}"));
    assert!(native_finite, "native pass: non-finite value");
}

/// Bit-exact fingerprint of the resident decode, to prove that a refactor does not
/// change any bit: replays 2048 tokens of the N2 golden without a head, then writes, for
/// 8 steps (the last ones in the sparse QSA regime), the argmax, logits and
/// hc residuals of each layer to `SARAGOSSA_FLASH_NEXT_BITS_OUT`. Two
/// binaries (before / after) must produce identical files.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4EXP_GOLDEN, SARAGOSSA_FLASH_NEXT_BITS_OUT"]
fn flash_next_step_bits_dump() {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    use std::io::Write;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let Some(golden) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN") else {
        return;
    };
    let out = std::env::var_os("SARAGOSSA_FLASH_NEXT_BITS_OUT")
        .expect("invariant: SARAGOSSA_FLASH_NEXT_BITS_OUT required");
    let (context, steps) = (2048, 8);
    let ids = n2_input_ids(std::path::Path::new(&golden));
    let mut session = FlashNextSession::open(
        Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"),
        context + steps,
        Some(&crate::MemoryGuard::process()),
    )
    .expect("invariant: session");
    for &token in &ids[..context] {
        session.replay(token).expect("invariant: replay");
    }
    let mut file = std::fs::File::create(&out).expect("invariant: output file");
    for &token in &ids[context..context + steps] {
        let step = session.step(token, true, true).expect("invariant: step");
        file.write_all(&step.argmax.to_le_bytes())
            .expect("invariant: write");
        let values = step
            .logits
            .into_iter()
            .flatten()
            .chain(step.layers.into_iter().flatten().flatten());
        for v in values {
            file.write_all(&v.to_le_bytes()).expect("invariant: write");
        }
    }
    eprintln!(
        "fingerprint written: {} steps after {context} tokens",
        steps
    );
}

/// Resident AR throughput: `SARAGOSSA_FLASH_NEXT_BENCH_RUNS` repetitions (3 by
/// default) of a 1024-token context (golden text, reset between
/// repetitions) then 256 timed greedy steps. Publishes, per
/// repetition, the wall throughput `tokens / total duration` (45 tok/s gate,
/// evaluated on the slowest), the median, p10/p90 and the per-step maximum, and the
/// CPU preparation time (embedding + PLE). Run only on an idle machine.
#[test]
#[ignore = "throughput: real weights, idle machine"]
fn bench_resident_decode_after_1k_context() {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let Some(golden) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN") else {
        return;
    };
    let runs: usize = crate::runtime_flags::env_var("SARAGOSSA_FLASH_NEXT_BENCH_RUNS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    assert!(
        runs > 0,
        "SARAGOSSA_FLASH_NEXT_BENCH_RUNS must be at least 1"
    );
    let (context, generated) = (1024, 256);
    let ids = n2_input_ids(std::path::Path::new(&golden));
    let mut session = FlashNextSession::open(
        Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"),
        context + generated,
        Some(&crate::MemoryGuard::process()),
    )
    .expect("invariant: session");
    let pct = |v: &[f64], q: f64| {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * q).round() as usize]
    };
    let mut slowest = f64::INFINITY;
    for run in 0..runs {
        session.reset().expect("invariant: reset");
        let mut next = 0;
        for &token in &ids[..context] {
            next = session
                .step(token, false, false)
                .expect("invariant: context")
                .argmax as usize;
        }
        let mut walls = Vec::with_capacity(generated);
        let mut hosts = Vec::with_capacity(generated);
        let mut encodes = Vec::with_capacity(generated);
        let started = std::time::Instant::now();
        for _ in 0..generated {
            let step = std::time::Instant::now();
            let out = session.step(next, false, false).expect("invariant: decode");
            walls.push(step.elapsed().as_secs_f64() * 1e3);
            hosts.push(out.host.as_secs_f64() * 1e3);
            encodes.push(out.encode.as_secs_f64() * 1e3);
            next = out.argmax as usize;
        }
        let throughput = generated as f64 / started.elapsed().as_secs_f64();
        slowest = slowest.min(throughput);
        eprintln!(
            "repetition {run}: {throughput:.1} tok/s ({generated} tokens / total duration); \
             per-step median {:.2} ms, p10 {:.2}, p90 {:.2}, max {:.2}; median CPU preparation {:.3} ms, median encoding {:.3} ms",
            pct(&walls, 0.5),
            pct(&walls, 0.1),
            pct(&walls, 0.9),
            pct(&walls, 1.0),
            pct(&hosts, 0.5),
            pct(&encodes, 0.5)
        );
    }
    eprintln!("45 tok/s gate at 1k: slowest repetition at {slowest:.1} tok/s");
    assert!(slowest.is_finite(), "throughput not measured: {slowest}");
    assert!(
        slowest >= 45.0,
        "throughput gate red: {slowest:.1} tok/s < 45"
    );
}

/// Validation at open: the Flash-Next configuration is accepted
/// (dense bound 2051, computed from budget and compression); each
/// unsupported variant is refused before any allocation.
#[test]
fn resident_config_validation_accepts_flash_next_and_refuses_variants() -> Result<()> {
    use super::session::validate_resident_config;
    use crate::qwen_loader::qwen4_exp::Qwen4ExpConfig;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/qwen4exp_mini/source/config.json");
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("invariant: fixture config"))
            .map_err(|e| InferError::Config(e.to_string()))?;
    let mut base = Qwen4ExpConfig::from_json(&json)?;
    // Resident geometry of Flash-Next on the fixture.
    (base.linear_key_dim, base.linear_value_dim, base.conv_kernel) = (128, 128, 4);
    (base.linear_key_heads, base.linear_value_heads) = (16, 48);
    (base.indexer_budget, base.indexer_compress) = (2048, 4);
    (base.head_dim, base.rotary_dim, base.indexer_head_dim) = (256, 64, 128);
    base.top_k = base.top_k.min(base.experts);
    assert_eq!(validate_resident_config(&base)?, 2051);
    type Edit = fn(&mut Qwen4ExpConfig);
    let variants: [(&str, Edit); 8] = [
        ("norm_topk_prob", |c| c.norm_topk_prob = false),
        ("gate SiLU", |c| c.sigmoid_output_gate = false),
        ("d_k 64", |c| c.linear_key_dim = 64),
        ("V heads", |c| c.linear_value_heads = 47),
        ("top-k 17", |c| (c.top_k, c.experts) = (17, 512)),
        ("budget", |c| c.indexer_budget = 2047),
        ("attention d 320", |c| c.head_dim = 320),
        ("indexer d 48", |c| c.indexer_head_dim = 48),
    ];
    for (label, edit) in variants {
        let mut config = base.clone();
        edit(&mut config);
        assert!(
            validate_resident_config(&config).is_err(),
            "{label} accepted"
        );
    }
    Ok(())
}

/// Recovery after failure: at token 6, an n-gram read then an encoding
/// (after layer 20) fail; the session keeps its position, restores KV
/// and PLE, then gives back bit for bit the logits of a session without failure. A
/// reset then replays the start of the sequence identically.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4EXP_GOLDEN"]
fn resident_session_recovers_after_ple_and_encode_failures() {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let Some(golden) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN") else {
        return;
    };
    let ids: Vec<usize> = n2_input_ids(std::path::Path::new(&golden))[..16].to_vec();
    let open = || {
        FlashNextSession::open(
            Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"),
            ids.len(),
            Some(&crate::MemoryGuard::process()),
        )
        .expect("invariant: session")
    };
    let expected: Vec<Vec<f32>> = {
        let mut session = open();
        // Session budget: own allocations, plus the executor's internal scratch
        // allocated at the first step, under `session_state_bytes`.
        let before = session.device_allocated_bytes();
        let first = session
            .step(ids[0], true, false)
            .expect("invariant: first step");
        let lazy = session.device_allocated_bytes().saturating_sub(before);
        let budget = super::session::session_state_bytes(
            &Qwen4ExpCheckpoint::open(&dir)
                .expect("invariant: checkpoint")
                .config,
            ids.len(),
        );
        let used = session.owned_state_bytes() + lazy;
        eprintln!("session: {used} bytes allocated ({lazy} at the first step), budget {budget}");
        assert!(
            used <= budget,
            "session allocations {used} > budget {budget}"
        );
        session.reset().expect("invariant: reset");
        drop(first);
        ids.iter()
            .map(|&t| {
                session
                    .step(t, true, false)
                    .expect("invariant: step")
                    .logits
                    .expect("invariant: logits")
            })
            .collect()
    };
    let mut session = open();
    for (t, &token) in ids.iter().enumerate() {
        if t == 6 {
            session.fail_next_ngram_read = true;
            assert!(
                session.step(token, true, false).is_err(),
                "PLE failure ignored"
            );
            assert_eq!(session.position(), 6);
            session.fail_encode_after_layer = Some(20);
            assert!(
                session.step(token, true, false).is_err(),
                "encoding failure ignored"
            );
            assert_eq!(session.position(), 6);
        }
        let got = session
            .step(token, true, false)
            .expect("invariant: resumed step");
        assert!(
            got.logits.expect("invariant: logits") == expected[t],
            "token {t}"
        );
    }
    // Reset: the sequence replayed from the start gives the same logits.
    session.reset().expect("invariant: reset");
    for (t, &token) in ids.iter().enumerate().take(4) {
        let got = session
            .step(token, true, false)
            .expect("invariant: step after reset");
        assert!(
            got.logits.expect("invariant: logits") == expected[t],
            "token {t} after reset"
        );
    }
    // Replay without a head then resume point: after the resume, the same
    // tokens give the same logits bit for bit; a point from before a reset
    // is refused.
    session.reset().expect("invariant: reset");
    session.replay(ids[0]).expect("invariant: replay");
    let point = session.checkpoint(None).expect("invariant: resume point");
    let after: Vec<Vec<f32>> = (1..4)
        .map(|t| {
            session
                .step(ids[t], true, false)
                .expect("invariant: step")
                .logits
                .expect("invariant: logits")
        })
        .collect();
    assert!(
        after[0] == expected[1],
        "replay without a head: logits of token 1"
    );
    session.restore(&point).expect("invariant: resume");
    for (i, t) in (1..4).enumerate() {
        let again = session
            .step(ids[t], true, false)
            .expect("invariant: resumed step")
            .logits
            .expect("invariant: logits");
        assert!(again == after[i], "token {t} after resume");
    }
    // Resume at an unaligned position (1) after crossing a block:
    // the raw keys of block 0 are restored, the recomputed pooled key
    // is identical (QSA layer 3, no effect on the logits in dense regime).
    let qsa_layer = 3;
    session.restore(&point).expect("invariant: resume");
    for &token in &ids[1..6] {
        session.step(token, false, false).expect("invariant: step");
    }
    let pooled_first = session
        .indexer_probe(qsa_layer, 1)
        .expect("invariant: probe")
        .pooled;
    session
        .restore(&point)
        .expect("invariant: resume after a block");
    for &token in &ids[1..4] {
        session.step(token, false, false).expect("invariant: step");
    }
    let pooled_again = session
        .indexer_probe(qsa_layer, 1)
        .expect("invariant: probe")
        .pooled;
    assert!(
        pooled_again == pooled_first,
        "pooled key of block 0 after unaligned resume"
    );
    // Lineage: a point taken on an abandoned branch is refused; the base
    // of the current branch stays reusable.
    let later = session.checkpoint(None).expect("invariant: later point");
    session
        .restore(&point)
        .expect("invariant: resume at the base");
    session
        .step(ids[5], false, false)
        .expect("invariant: other branch");
    assert!(
        session.restore(&later).is_err(),
        "point of an abandoned branch accepted"
    );
    session.restore(&point).expect("invariant: reusable base");
    session.reset().expect("invariant: reset");
    assert!(
        session.restore(&point).is_err(),
        "point from before a reset accepted"
    );
    for (t, &token) in ids.iter().enumerate().take(4) {
        let got = session.step(token, true, false).expect("invariant: step");
        assert!(
            got.logits.expect("invariant: logits") == expected[t],
            "token {t} after reset"
        );
    }
    // Reset failing after a few layers, capacity not saturated (4 / 16):
    // the next step is refused by the invalidation, not by the capacity; a
    // full reset rehabilitates the session.
    session.fail_reset_after_layer = Some(3);
    assert!(session.reset().is_err(), "reset failure ignored");
    let refused = session
        .step(ids[4], true, false)
        .err()
        .expect("invariant: step accepted after a partial reset");
    assert!(
        refused.to_string().contains("session invalidated"),
        "unexpected refusal: {refused}"
    );
    let refused = session
        .checkpoint(None)
        .err()
        .expect("invariant: point taken on an invalidated session");
    assert!(
        refused.to_string().contains("session invalidated"),
        "unexpected refusal: {refused}"
    );
    session.reset().expect("invariant: full reset");
    for (t, &token) in ids.iter().enumerate().take(2) {
        let got = session
            .step(token, true, false)
            .expect("invariant: step after full reset");
        assert!(
            got.logits.expect("invariant: logits") == expected[t],
            "token {t} after full reset"
        );
    }
}

/// Memory guard of the load: a ceiling equal to the final resident state is
/// refused, because one stage has a transient peak (CPU copies of the triplets,
/// stacking of the experts); a ceiling equal to the peak is accepted. The simulation
/// follows the order of the real load, on the converted N1 fixture.
#[cfg(feature = "devtools")]
#[test]
fn load_plan_guard_refuses_transient_peak_above_final_resident() -> Result<()> {
    use super::weights::load_plan;
    use crate::devtools::convert::{convert_qwen4exp, ConvertOptions};
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    use crate::{MemoryGuard, MemoryLimits};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    let dst = tempfile::tempdir().expect("invariant: temporary directory");
    convert_qwen4exp(&ConvertOptions {
        src: std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen4exp_mini/source"),
        dst: dst.path().to_path_buf(),
        source_revision: "fixture".to_string(),
        source_repo: None,
        converter_commit: None,
        only: None,
        verify: false,
        plan_only: false,
    })?;
    let ckpt = Qwen4ExpCheckpoint::open(dst.path())?;
    let plan_for = |ahead| {
        crate::runtime_flags::with_qwen4_prefill_no_cast(false, || {
            crate::runtime_flags::with_qwen4_encode_ahead(ahead, || load_plan(&ckpt))
        })
    };
    let plan = plan_for(false);
    let candidate = plan_for(true);
    assert_eq!(plan.len(), 3 + ckpt.config.layer_kinds.len());
    assert!(plan
        .iter()
        .map(|s| (s.resident, s.transient))
        .eq(candidate.iter().map(|s| (s.resident, s.transient))));
    let injection_bytes = (ckpt.config.hc_count * ckpt.config.hc_width() * 2) as u64;
    for (index, stage) in plan[3..].iter().enumerate() {
        let (packed, affine_meta, floats) =
            ckpt.resident_bytes_by_kind(&Qwen4ExpCheckpoint::layer_prefix(index));
        assert_eq!(
            stage.resident,
            packed + affine_meta + 4 * floats + 2 * injection_bytes,
            "both HC bf16 copies must be budgeted"
        );
        assert_eq!(
            stage.transient,
            2 * (packed + 2 * affine_meta) + injection_bytes,
            "the bf16 upload vector must be budgeted"
        );
    }
    let total: u64 = plan.iter().map(|s| s.resident).sum();
    let mut before = 0;
    let mut peak = 0;
    for stage in &plan {
        peak = peak.max(before + stage.resident + stage.transient);
        before += stage.resident;
    }
    assert!(peak > total, "no transient peak: {peak} ≤ {total}");
    let simulate = |plan: &[super::weights::LoadStage], cap: u64| -> Result<()> {
        let current = Arc::new(AtomicU64::new(0));
        let probe = Arc::clone(&current);
        let guard = MemoryGuard::from_limits(
            true,
            MemoryLimits {
                static_cap: Some(cap),
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
            Arc::new(move || Some(probe.load(Ordering::Relaxed))),
        );
        for stage in plan {
            stage.check(Some(&guard))?;
            current.fetch_add(stage.resident, Ordering::Relaxed);
        }
        Ok(())
    };
    for stages in [&plan, &candidate] {
        assert!(
            matches!(simulate(stages, total), Err(InferError::MemoryGuard(_))),
            "ceiling at the final resident accepted despite the peak"
        );
        simulate(stages, peak)?;
    }
    Ok(())
}

/// GPU profile per brick after a 1024-token context (128 greedy steps).
/// Run with `SARAGOSSA_FLASH_NEXT_PROFILE=1` (time per brick) or `2`
/// (also show unions and step wall), and
/// `SARAGOSSA_RUST_DECODE_PROFILE=1` (dispatches per step), idle machine.
#[cfg(feature = "devtools")]
#[test]
#[ignore = "profile: real weights, idle machine"]
fn profile_resident_decode_after_1k_context() {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let Some(golden) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN") else {
        return;
    };
    let (context, generated) = (1024, 128);
    let ids = n2_input_ids(std::path::Path::new(&golden));
    let mut session = FlashNextSession::open(
        Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"),
        context + generated,
        Some(&crate::MemoryGuard::process()),
    )
    .expect("invariant: session");
    let mut next = 0;
    for &token in &ids[..context] {
        next = session
            .step(token, false, false)
            .expect("invariant: context")
            .argmax as usize;
    }
    session
        .profiler_mut()
        .expect("invariant: SARAGOSSA_FLASH_NEXT_PROFILE=1 or 2 required")
        .clear();
    let started = std::time::Instant::now();
    for _ in 0..generated {
        next = session
            .step(next, false, false)
            .expect("invariant: decode")
            .argmax as usize;
    }
    let wall = started.elapsed().as_secs_f64() * 1e3 / generated as f64;
    let report = session.profiler_mut().expect("invariant: profile").report();
    let gpu = report.sum_ms_per_step;
    report.print_header(
        format!(
            "profile after {context} tokens, {generated} steps: {wall:.2} ms/step wall (profiled), GPU {gpu:.2} ms{}, {:.0} dispatches/step",
            report.sum_suffix(),
            report.dispatches_per_step,
        ),
        |line| eprintln!("{line}"),
    );
    if let Some(span) = report.wall_ms_per_step {
        eprintln!("  GPU step wall {span:.6} ms/step");
    }
    let stages = report.wall_ms_per_step.is_some();
    for row in report.rows {
        let percent = if stages && gpu == 0.0 {
            0.0
        } else {
            100.0 * row.ms_per_step / gpu
        };
        eprintln!("{}", row.step_line(stages, percent));
    }
    profile_rows_rest(&session).expect("invariant: profile of the rest");
    profile_rows_deltanet_moe(&session).expect("invariant: DeltaNet and MoE profile");
}

/// Step 6 D, in-situ measurements on the real weights (all layers, hence
/// read from DRAM), in strict greedy verification: a whole DeltaNet layer
/// against its R-row matmuls (in-situ rest = scan, conv, norms,
/// gates), and the whole MoE in R rows by the existing kernel against the
/// single-row MoE, with the bit-exactness of each row. Warm-up, then minimum of 3.
/// The DeltaNet states advance: the session is not usable afterwards.
#[cfg(feature = "devtools")]
fn profile_rows_deltanet_moe(session: &FlashNextSession) -> Result<()> {
    use crate::metal_backend::{
        install_verify_greedy_scope, with_verify_strict_override,
        MetalLinearAttnResidentPairWeights,
    };
    let (executor, _, _, hidden) = session.head_parts();
    let parts = session.deltanet_and_moe();
    let queue = executor.device().new_command_queue();
    let best_of = |encode: &dyn Fn(
        &metal::ComputeCommandEncoderRef,
        &mut Vec<Buffer>,
    ) -> Result<()>|
     -> Result<f64> {
        let mut best = f64::INFINITY;
        for round in 0..4 {
            let mut owned = Vec::new();
            let command_buffer = queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encode(encoder, &mut owned)?;
            encoder.end_encoding();
            let started = std::time::Instant::now();
            commit_and_wait(command_buffer)?;
            if round > 0 {
                best = best.min(started.elapsed().as_secs_f64());
            }
        }
        Ok(best)
    };
    // Comparison published in three classes: bit-identical, identical up
    // to the sign of zeros, different.
    #[derive(Default)]
    struct Exactness {
        bits: usize,
        signed_zero: usize,
        different: usize,
    }
    impl Exactness {
        fn add(&mut self, a: &[f32], b: &[f32]) {
            let same = |zero: bool| {
                a.iter()
                    .zip(b)
                    .all(|(x, y)| x.to_bits() == y.to_bits() || (zero && *x == 0.0 && *y == 0.0))
            };
            if same(false) {
                self.bits += 1;
            } else if same(true) {
                self.signed_zero += 1;
            } else {
                self.different += 1;
            }
        }
        fn report(&self) -> String {
            format!(
                "{} bit-identical, {} identical up to the sign of zeros, {} different",
                self.bits, self.signed_zero, self.different
            )
        }
    }
    let value_dim = parts.dims.value_dim;
    let mut rng = DeterministicF32::new(0x6f);
    let x_host = rng.fill(4 * hidden, -1.0, 1.0);
    let v_host = rng.fill(4 * value_dim, -1.0, 1.0);
    let x = buffer(executor, &x_host);
    let v = buffer(executor, &v_host);
    let x_rows: Vec<_> = (0..4)
        .map(|r| buffer(executor, &x_host[r * hidden..(r + 1) * hidden]))
        .collect();
    let v_rows: Vec<_> = (0..4)
        .map(|r| buffer(executor, &v_host[r * value_dim..(r + 1) * value_dim]))
        .collect();
    // Matmuls of a DeltaNet layer through their separate weights: (weights, input in
    // rows, inputs per row, input dimension).
    fn projections(
        w: &crate::metal_backend::MetalLinearAttnResidentDenseWeights,
    ) -> Vec<(&MetalLinearWeightBuffers, bool)> {
        let mut list = Vec::new();
        for pair in [&w.qkv_z, &w.beta_gate] {
            match pair {
                MetalLinearAttnResidentPairWeights::Concat(weight) => list.push((weight, true)),
                MetalLinearAttnResidentPairWeights::Split { first, second } => {
                    list.push((first, true));
                    list.push((second, true));
                }
            }
        }
        list.push((&w.out_proj, false));
        list
    }
    let max_out = 4 * (parts.dims.conv_dim + 2 * value_dim + hidden);
    let out = zeros(executor, max_out);
    let _greedy = install_verify_greedy_scope(true);
    with_verify_strict_override(true, || -> Result<()> {
        let layer_out = zeros(executor, hidden);
        let t_dn = best_of(&|encoder, _| {
            for (weights, state) in &parts.linear {
                executor.encode_linear_attn_resident_dense_buffers(
                    encoder, &x_rows[0], None, &layer_out, weights, state, parts.spec, parts.dims,
                )?;
            }
            Ok(())
        })?;
        let mut line = format!(
            "DeltaNet in situ ({} layers): whole layer {:.3} ms",
            parts.linear.len(),
            t_dn * 1e3
        );
        let mut mono = 0.0;
        for rows in 1..=4 {
            let t = best_of(&|encoder, _| {
                for (weights, _) in &parts.linear {
                    for (weight, on_x) in projections(weights) {
                        let (input, in_dim) = if on_x { (&x, hidden) } else { (&v, value_dim) };
                        executor
                            .encode_matmul_weight_buffers(
                                encoder, input, rows, in_dim, weight, &out, true,
                            )
                            .map(|_| ())?;
                    }
                }
                Ok(())
            })?;
            if rows == 1 {
                mono = t;
                line += &format!(
                    "; R1 matmuls {:.3} ms, in-situ rest {:.3} ms",
                    t * 1e3,
                    (t_dn - t) * 1e3
                );
            } else {
                line += &format!(" ; matmuls R{rows} {:.3} ms (ρ {:.2})", t * 1e3, t / mono);
            }
        }
        // Exactness of the projections of all layers, R = 2..4: each
        // row against its single-row matmul.
        let mut exact = Exactness::default();
        for (weights, _) in &parts.linear {
            for (weight, on_x) in projections(weights) {
                let (input, rows_in, in_dim) = if on_x {
                    (&x, &x_rows, hidden)
                } else {
                    (&v, &v_rows, value_dim)
                };
                for rows in 2..=4 {
                    let command_buffer = queue.new_command_buffer();
                    let encoder = command_buffer.new_compute_command_encoder();
                    let out_dim = executor.encode_matmul_weight_buffers(
                        encoder, input, rows, in_dim, weight, &out, true,
                    )?;
                    let singles: Vec<_> = (0..rows).map(|_| zeros(executor, out_dim)).collect();
                    for (row, single) in rows_in.iter().zip(&singles) {
                        executor.encode_matmul_weight_buffers(
                            encoder, row, 1, in_dim, weight, single, true,
                        )?;
                    }
                    encoder.end_encoding();
                    commit_and_wait(command_buffer)?;
                    let all = read_f32_buffer(&out, rows * out_dim)?;
                    for (r, single) in singles.iter().enumerate() {
                        exact.add(
                            &read_f32_buffer(single, out_dim)?,
                            &all[r * out_dim..(r + 1) * out_dim],
                        );
                    }
                }
            }
        }
        eprintln!("{line}; rows (all layers, R = 2..4): {}", exact.report());

        // MoE: single-row (step path) then rows (verification kernel).
        let moe_out = zeros(executor, 4 * hidden);
        let residual = zeros(executor, 4 * hidden);
        let t_moe = best_of(&|encoder, owned| {
            for weights in &parts.moe {
                executor.encode_moe_shared_buffers(
                    encoder,
                    owned,
                    &x_rows[0],
                    None,
                    &moe_out,
                    hidden,
                    weights,
                    parts.top_k,
                )?;
            }
            Ok(())
        })?;
        let mut line = format!(
            "MoE in situ ({} layers): single-row {:.3} ms",
            parts.moe.len(),
            t_moe * 1e3
        );
        for rows in 2..=4 {
            let t = best_of(&|encoder, owned| {
                for weights in &parts.moe {
                    executor.encode_moe_shared_buffers_verify_rows(
                        encoder,
                        owned,
                        &x,
                        &residual,
                        &moe_out,
                        rows,
                        hidden,
                        weights,
                        parts.top_k,
                        true,
                        None,
                        None,
                    )?;
                }
                Ok(())
            })?;
            line += &format!(" ; R{rows} {:.3} ms (ρ {:.2})", t * 1e3, t / t_moe);
        }
        // Exactness, R = 2..4, layer by layer: each row against the
        // step's single-row MoE (without residual, as in decode).
        let mut exact = Exactness::default();
        for weights in &parts.moe {
            for rows in 2..=4 {
                let mut owned = Vec::new();
                let singles: Vec<_> = (0..rows).map(|_| zeros(executor, hidden)).collect();
                let command_buffer = queue.new_command_buffer();
                let encoder = command_buffer.new_compute_command_encoder();
                executor.encode_moe_shared_buffers_verify_rows(
                    encoder,
                    &mut owned,
                    &x,
                    &residual,
                    &moe_out,
                    rows,
                    hidden,
                    weights,
                    parts.top_k,
                    true,
                    None,
                    None,
                )?;
                for (row, single) in x_rows.iter().zip(&singles) {
                    executor.encode_moe_shared_buffers(
                        encoder,
                        &mut owned,
                        row,
                        None,
                        single,
                        hidden,
                        weights,
                        parts.top_k,
                    )?;
                }
                encoder.end_encoding();
                commit_and_wait(command_buffer)?;
                let all = read_f32_buffer(&moe_out, rows * hidden)?;
                for (r, single) in singles.iter().enumerate() {
                    exact.add(
                        &read_f32_buffer(single, hidden)?,
                        &all[r * hidden..(r + 1) * hidden],
                    );
                }
            }
        }
        eprintln!(
            "{line}; rows ({} layers, R = 2..4): {}",
            parts.moe.len(),
            exact.report()
        );
        Ok(())
    })
}

/// Step 6 D, rest of the step outside matmuls: latency of a dispatch followed by
/// a barrier (share amortized by a row kernel, which keeps one dispatch for
/// R rows), and head argmax in rows on the real u6 lm_head, against R
/// single-row argmax (ρ and index equality). Each measurement: warm-up, then
/// minimum of 3 command buffers.
#[cfg(feature = "devtools")]
fn profile_rows_rest(session: &FlashNextSession) -> Result<()> {
    let (executor, kernels, lm_head, hidden) = session.head_parts();
    let queue = executor.device().new_command_queue();
    let best_of = |encode: &dyn Fn(&metal::ComputeCommandEncoderRef) -> Result<()>| -> Result<f64> {
        let mut best = f64::INFINITY;
        for round in 0..4 {
            let command_buffer = queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encode(encoder)?;
            encoder.end_encoding();
            let started = std::time::Instant::now();
            commit_and_wait(command_buffer)?;
            if round > 0 {
                best = best.min(started.elapsed().as_secs_f64());
            }
        }
        Ok(best)
    };
    // Latency of a small dispatch (copy of 1 to 10,240 words) and of its barrier.
    let source = zeros(executor, 4 * 10_240);
    let target = zeros(executor, 4 * 10_240);
    let count = 2000;
    for len in [1_usize, 10_240, 4 * 10_240] {
        let elapsed = best_of(&|encoder| {
            for _ in 0..count {
                encoder.set_compute_pipeline_state(&kernels.copy_u32);
                encoder.set_buffer(0, Some(&source), 0);
                encoder.set_buffer(1, Some(&target), 0);
                super::set_value(encoder, 2, &[len as u32, 0]);
                super::dispatch_1d(encoder, len);
                crate::metal_backend::post_dispatch_barrier(encoder);
            }
            Ok(())
        })?;
        eprintln!(
            "dispatch + barrier, copy of {len} words: {:.2} µs",
            elapsed * 1e6 / count as f64
        );
    }
    // Head argmax: R single-row against one row pass.
    let mut rng = DeterministicF32::new(0x6e);
    let input = buffer(executor, &rng.fill(4 * hidden, -1.0, 1.0));
    let rows_in: Vec<_> = (0..4)
        .map(|r| -> Result<Buffer> {
            let row = zeros(executor, hidden);
            let command_buffer = queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            executor.encode_copy_with_offsets(
                encoder,
                &input,
                (r * hidden * 4) as u64,
                &row,
                0,
                hidden,
            )?;
            encoder.end_encoding();
            commit_and_wait(command_buffer)?;
            Ok(row)
        })
        .collect::<Result<_>>()?;
    let indices = zeros(executor, 4);
    let singles: Vec<_> = (0..4).map(|_| zeros(executor, 1)).collect();
    let mono = best_of(&|encoder| {
        let mut owned = Vec::new();
        executor.encode_lm_head_argmax_buffers(
            encoder,
            &mut owned,
            &rows_in[0],
            lm_head,
            &singles[0],
            hidden,
        )
    })?;
    let mut line = format!("head argmax (real u6): single-row {:.2} ms", mono * 1e3);
    for rows in 2..=4 {
        let batched = best_of(&|encoder| {
            executor.encode_lm_head_argmax_rows_buffers(
                encoder, &input, lm_head, &indices, 0, 0, rows, hidden,
            )
        })?;
        let command_buffer = queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let mut owned = Vec::new();
        for r in 0..rows {
            executor.encode_lm_head_argmax_buffers(
                encoder,
                &mut owned,
                &rows_in[r],
                lm_head,
                &singles[r],
                hidden,
            )?;
        }
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let all = crate::metal_backend::read_u32_buffer(&indices, rows)?;
        let mut same = true;
        for (r, single) in singles.iter().take(rows).enumerate() {
            same &= crate::metal_backend::read_u32_buffer(single, 1)?[0] == all[r];
        }
        line += &format!(
            " ; R{rows} ρ {:.2}{}",
            batched / mono,
            if same {
                " same indices"
            } else {
                " DIFFERENT indices"
            }
        );
    }
    eprintln!("{line}");
    Ok(())
}

/// Micro-benchmark of the pieces of a hyper-connection at real shapes
/// (4 × 2560, rank 320): each piece encoded 200 times in a command
/// buffer, wall time per call. Profile diagnostic, idle machine.
#[test]
#[ignore = "throughput diagnostic, idle machine"]
fn bench_hc_pieces_at_real_dims() -> Result<()> {
    let Some(executor) = executor()? else {
        return Ok(());
    };
    let kernels = FlashNextKernels::new(executor.device())?;
    let dims = HcDims {
        hidden: 2560,
        hc: 4,
        lowrank: 320,
        eps: 1.0e-6,
    };
    let width = dims.width();
    let mut rng = DeterministicF32::new(7);
    let (down, _) = u8_weight(&executor, &mut rng, dims.lowrank, width, 0.05)?;
    let (up, _) = u8_weight(&executor, &mut rng, width, dims.lowrank, 0.2)?;
    let inject = buffer(&executor, &rng.fill(4 * width, -0.02, 0.02));
    let norm = buffer(&executor, &rng.fill(width, -0.3, 0.3));
    let h = buffer(&executor, &rng.fill(width, -2.0, 2.0));
    let scratch = HcScratch {
        normed_bf16: None,
        normed: zeros(&executor, width),
        low: zeros(&executor, dims.lowrank),
        up: zeros(&executor, width),
        inject: zeros(&executor, 4 * super::hc::INJECT_CHUNKS),
        down_partial: zeros(&executor, dims.lowrank * super::hc::DOWN_CHUNKS),
    };
    let x = zeros(&executor, dims.hidden);
    let out = zeros(&executor, width);
    let queue = executor.device().new_command_queue();
    let reps = 200;
    let time = |label: &str,
                encode: &dyn Fn(&metal::ComputeCommandEncoderRef) -> Result<()>|
     -> Result<()> {
        for warm in [true, false] {
            let command_buffer = queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            for _ in 0..reps {
                encode(encoder)?;
            }
            encoder.end_encoding();
            let started = std::time::Instant::now();
            commit_and_wait(command_buffer)?;
            if !warm {
                eprintln!(
                    "{label:28} {:8.2} µs/call",
                    started.elapsed().as_secs_f64() * 1e6 / reps as f64
                );
            }
        }
        Ok(())
    };
    time("grouped norm (1+w)", &|e| {
        super::ple::encode_rms_norm_1p(&kernels, e, &h, &norm, &scratch.normed, dims)?;
        Ok(())
    })?;
    time("Down u8 standard qmv (fallback)", &|e| {
        executor
            .encode_matmul_weight_buffers(e, &scratch.normed, 1, width, &down, &scratch.low, true)
            .map(|_| ())
    })?;
    time("Up u8 [10240, 320]", &|e| {
        executor
            .encode_matmul_weight_buffers(e, &scratch.low, 1, dims.lowrank, &up, &scratch.up, true)
            .map(|_| ())
    })?;
    let weights = HcWeights {
        norm: norm.clone(),
        down: down.clone(),
        up: up.clone(),
        inject: Some(inject.clone()),
        up_mix: None,
        inject_bf16: None,
    };
    let no_inject = HcWeights {
        norm: norm.clone(),
        down: down.clone(),
        up: up.clone(),
        inject: None,
        up_mix: None,
        inject_bf16: None,
    };
    time("mix without injection", &|e| {
        encode_hc_mix(
            &kernels,
            &executor,
            e,
            &no_inject,
            &scratch,
            dims,
            &h,
            &x,
            &mut HcDecode::default(),
            #[cfg(feature = "devtools")]
            None,
        )
    })?;
    time("full mix (6 dispatches)", &|e| {
        encode_hc_mix(
            &kernels,
            &executor,
            e,
            &weights,
            &scratch,
            dims,
            &h,
            &x,
            &mut HcDecode::default(),
            #[cfg(feature = "devtools")]
            None,
        )
    })?;
    time("combine", &|e| {
        encode_hc_combine(&kernels, e, &scratch, dims, &h, &x, &out)?;
        Ok(())
    })?;
    Ok(())
}

/// Injection in slices: the sum of the partials covers the whole row, including
/// when the width is not divisible by the number of slices.
#[test]
fn hc_inject_partials_cover_widths_not_divisible_by_chunks() -> Result<()> {
    use super::hc::INJECT_CHUNKS;
    let Some(executor) = executor()? else {
        return Ok(());
    };
    let kernels = FlashNextKernels::new(executor.device())?;
    let mut rng = DeterministicF32::new(0x1c);
    for width in [10_240_usize, 10_248, 1_000, 37] {
        let normed = rng.fill(width, -1.0, 1.0);
        let w = rng.fill(4 * width, -0.5, 0.5);
        let partial = zeros(&executor, 4 * INJECT_CHUNKS);
        let queue = executor.device().new_command_queue();
        let command_buffer = queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&kernels.hc_inject_partial);
        encoder.set_buffer(0, Some(&buffer(&executor, &normed)), 0);
        encoder.set_buffer(1, Some(&buffer(&executor, &w)), 0);
        encoder.set_buffer(2, Some(&partial), 0);
        super::set_value(encoder, 3, &[width as u32, INJECT_CHUNKS as u32]);
        encoder.dispatch_thread_groups(
            metal::MTLSize::new(INJECT_CHUNKS as u64, 4, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let got = read_f32_buffer(&partial, 4 * INJECT_CHUNKS)?;
        for row in 0..4 {
            let sum: f32 = got[row * INJECT_CHUNKS..(row + 1) * INJECT_CHUNKS]
                .iter()
                .sum();
            let want: f64 = (0..width)
                .map(|d| f64::from(w[row * width + d]) * f64::from(normed[d]))
                .sum();
            assert!(
                (f64::from(sum) - want).abs() <= 1.0e-4 * want.abs().max(1.0),
                "width {width}, row {row}: {sum} against {want}"
            );
        }
    }
    Ok(())
}

/// The HC Down 4x4 kernel writes the same bits as rows8, with output and input
/// rows that do not fill a threadgroup.
#[test]
fn hc_down_output_rows_layouts_keep_the_rows8_bits() -> Result<()> {
    let Some(executor) = executor()? else {
        return Ok(());
    };
    let kernels = FlashNextKernels::new(executor.device())?;
    let mut rng = DeterministicF32::new(0x0b_d0);
    let chunks = 8_usize;
    let (out_dim, in_dim, rows) = (37_usize, 2048_usize, 13_usize);
    let (weight, _) = u8_weight(&executor, &mut rng, out_dim, in_dim, 0.05)?;
    let MetalLinearWeightBuffers::AffineQuantized {
        packed,
        packed_offset,
        scales,
        scales_offset,
        biases,
        biases_offset,
        packed_cols,
        groups,
        ..
    } = &weight
    else {
        return Err(InferError::Config("u8 weight is not affine".into()));
    };
    let lhs = buffer(&executor, &rng.fill(rows * in_dim, -1.0, 1.0));
    let run = |pipeline: &metal::ComputePipelineState, rb: usize, ob: usize| -> Result<Vec<f32>> {
        let partial = zeros(&executor, rows * out_dim * chunks);
        let queue = executor.device().new_command_queue();
        let command_buffer = queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&lhs), 0);
        encoder.set_buffer(1, Some(packed), *packed_offset);
        encoder.set_buffer(2, Some(scales), *scales_offset);
        encoder.set_buffer(3, Some(biases), *biases_offset);
        encoder.set_buffer(4, Some(&partial), 0);
        super::set_value(
            encoder,
            5,
            &[
                out_dim as u32,
                in_dim as u32,
                *packed_cols as u32,
                *groups as u32,
            ],
        );
        super::set_value(encoder, 6, &(chunks as u32));
        super::set_value(encoder, 7, &(rows as u32));
        encoder.dispatch_thread_groups(
            metal::MTLSize::new(
                chunks as u64,
                out_dim.div_ceil(8 * ob) as u64,
                rows.div_ceil(rb) as u64,
            ),
            metal::MTLSize::new(256, 1, 1),
        );
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        read_f32_buffer(&partial, rows * out_dim * chunks)
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let want = bits(&run(&kernels.qmv_u8_splitk_rows8, 8, 1)?);
    let got = bits(&run(&kernels.qmv_u8_splitk_rows_ob, 4, 4)?);
    assert_eq!(got, want, "layout 4x4");
    Ok(())
}

/// Indexer top-512 (exact radix): at identical scores, same blocks as
/// `select_for_query`, ties included: random, all zero, −0.0 and +0.0
/// mixed, massive ties at the threshold, 511 / 512 / 513 / 8192 / 65,536 blocks.
#[test]
fn flash_next_index_topk_matches_cpu_selection() -> Result<()> {
    use crate::qwen4_exp::attention::{select_for_query, QsaDims};
    let Some(executor) = executor()? else {
        return Ok(());
    };
    let kernels = FlashNextKernels::new(executor.device())?;
    let d = QsaDims {
        heads: 24,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 1.0e7,
        index_heads: 4,
        index_head_dim: 128,
        budget: 2048,
        compress: 4,
        eps: 1.0e-6,
    };
    let keep = 512;
    let mut rng = DeterministicF32::new(0x70_9512);
    let mut cases: Vec<Vec<f32>> = Vec::new();
    for count in [513_usize, 8192, 65_536] {
        cases.push(rng.fill(count, 0.0, 3.0));
    }
    cases.push(vec![0.0; 2000]);
    cases.push(
        (0..2000)
            .map(|i| if i % 3 == 0 { -0.0 } else { 0.0 })
            .collect(),
    );
    let mut ties = rng.fill(4000, 0.0, 1.0);
    for i in (0..4000).step_by(5) {
        ties[i] = 0.75;
    }
    cases.push(ties);
    let mut quantized: Vec<f32> = rng
        .fill(6000, 0.0, 1.0)
        .iter()
        .map(|v| (v * 8.0).floor() / 8.0)
        .collect();
    quantized[17] = 0.0;
    cases.push(quantized);
    let queue = executor.device().new_command_queue();
    for (case, scores) in cases.iter().enumerate() {
        let count = scores.len();
        let selected = executor.device().new_buffer(
            (keep * 4) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        let command_buffer = queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&kernels.index_topk);
        encoder.set_buffer(0, Some(&buffer(&executor, scores)), 0);
        encoder.set_buffer(1, Some(&selected), 0);
        super::set_value(encoder, 2, &[count as u32, keep as u32]);
        encoder.dispatch_thread_groups(
            metal::MTLSize::new(1, 1, 1),
            metal::MTLSize::new(1024, 1, 1),
        );
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let got: Vec<usize> = crate::metal_backend::read_u32_buffer(&selected, keep)?
            .into_iter()
            .map(|b| b as usize)
            .collect();
        // Blocks retained by the CPU (sorted tokens → blocks), with `+ 0.0` like `query_block_scores`.
        let normalized: Vec<f32> = scores.iter().map(|s| s + 0.0).collect();
        let tokens = select_for_query(&normalized, count * 4, d);
        let want: Vec<usize> = tokens.chunks_exact(4).map(|c| c[0] / 4).collect();
        assert_eq!(got, want, "case {case} ({count} blocks)");
    }
    Ok(())
}

/// Check prefix/remaining directly: selection alone can hide a wrong threshold
/// when every score is kept. Sparse bins cross local, SIMD and half-row edges.
#[test]
fn flash_next_index_topk_decode_merge_matches_serial_scan() -> Result<()> {
    use crate::metal_backend::{read_u32_buffer, EncoderEndGuard};

    let Some(executor) = executor()? else {
        eprintln!("skipping decode top-k merge exactness: no Metal device");
        return Ok(());
    };
    let device = executor.device();
    let kernels = FlashNextKernels::new(device)?;
    let queue = device.new_command_queue();
    for (shift, prefix) in [(21_u32, 0), (10, 0x3f80_0000), (0, 0x3f80_4000)] {
        let bins = if shift == 0 { 1024 } else { 2048 };
        for groups in [1_usize, 29, 113, 256] {
            let mut partials = vec![0_u32; groups * 2048];
            let mut histogram = vec![0_u32; bins];
            for group in 0..groups {
                for bin in [
                    0,
                    1,
                    2,
                    31,
                    32,
                    63,
                    64,
                    bins / 2 - 1,
                    bins / 2,
                    bins - 65,
                    bins - 64,
                    bins - 33,
                    bins - 32,
                    bins - 3,
                    bins - 2,
                    bins - 1,
                ] {
                    let n = ((group + bin) % 4) as u32;
                    partials[group * 2048 + bin] = n;
                    histogram[bin] += n;
                }
                // The last digit must ignore the stale upper half of every row.
                partials[group * 2048 + bins..(group + 1) * 2048].fill(u32::MAX);
            }
            let total: u32 = histogram.iter().sum();
            let mut quotas = vec![1, total];
            let mut above = 0;
            for &n in histogram.iter().rev() {
                above += n;
                if n != 0 {
                    quotas.push(above);
                    if above < total {
                        quotas.push(above + 1);
                    }
                }
            }
            quotas.sort_unstable();
            quotas.dedup();
            let partials = device.new_buffer_with_data(
                partials.as_ptr().cast(),
                std::mem::size_of_val(partials.as_slice()) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let command_buffer = queue.new_command_buffer();
            let guard = EncoderEndGuard::new(command_buffer.new_compute_command_encoder());
            let encoder = guard.encoder();
            encoder.set_compute_pipeline_state(&kernels.index_topk_decode_merge);
            encoder.set_buffer(2, Some(&partials), 0);
            let mut outputs = Vec::new();
            for remaining in quotas {
                let mut above = 0;
                let mut expected = [u32::MAX; 2];
                for (bin, &n) in histogram.iter().enumerate().rev() {
                    if above + n >= remaining {
                        expected = [prefix | ((bin as u32) << shift), remaining - above];
                        break;
                    }
                    above += n;
                }
                // Shift 21 must ignore stale state; later shifts must use the
                // saved quota, even when dims.y still contains the original keep.
                let initial = if shift == 21 {
                    [u32::MAX; 2]
                } else {
                    [prefix, remaining]
                };
                let state = device.new_buffer_with_data(
                    initial.as_ptr().cast(),
                    std::mem::size_of_val(&initial) as u64,
                    MTLResourceOptions::StorageModeShared,
                );
                encoder.set_buffer(3, Some(&state), 0);
                super::set_value(
                    encoder,
                    4,
                    &[
                        (groups * 1024) as u32,
                        if shift == 21 { remaining } else { total },
                        groups as u32,
                        shift,
                    ],
                );
                encoder.dispatch_thread_groups(
                    metal::MTLSize::new(1, 1, 1),
                    metal::MTLSize::new(1024, 1, 1),
                );
                outputs.push((remaining, expected, state));
            }
            guard.end();
            commit_and_wait(command_buffer)?;
            for (remaining, expected, state) in outputs {
                assert_eq!(
                    read_u32_buffer(&state, 2)?,
                    expected,
                    "shift={shift}, groups={groups}, remaining={remaining}, total={total}"
                );
            }
        }
    }
    Ok(())
}

/// Decode selection must retain the oracle's exact threshold, earliest ties and
/// index order, including partial SIMD/groups, tie quotas spanning slices and
/// scratch reused at new lengths and keep values.
#[test]
fn flash_next_index_topk_decode_b_matches_oracle() -> Result<()> {
    use super::index_topk::{encode_topk, DecodeTopk, TopkScratch};
    use crate::metal_backend::{read_u32_buffer, EncoderEndGuard};

    let Some(executor) = executor()? else {
        eprintln!("skipping decode top-k exactness: no Metal device");
        return Ok(());
    };
    let kernels = FlashNextKernels::new(executor.device())?;
    let capacity = 262_144;
    let scratch = TopkScratch::new(executor.device(), capacity);
    let scratch_bytes = scratch.partials.length() + scratch.state.length();
    assert_eq!(scratch_bytes, 2_097_160);
    assert_eq!(
        scratch_bytes,
        (TopkScratch::words(capacity) * std::mem::size_of::<u32>()) as u64,
        "allocation must match the session budget, including aliased slice counts"
    );
    let queue = executor.device().new_command_queue();
    let check = |case: &str, scores: &[f32], keep: usize| -> Result<()> {
        let count = scores.len();
        let scores = buffer(&executor, scores);
        // Fresh sentinels detect missing writes and writes beyond keep.
        let sentinel = vec![u32::MAX; keep + 16];
        let outputs: [Buffer; 2] = std::array::from_fn(|_| {
            executor.device().new_buffer_with_data(
                sentinel.as_ptr().cast(),
                std::mem::size_of_val(sentinel.as_slice()) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        });
        let variants = [DecodeTopk::Oracle, DecodeTopk::B];
        let command_buffer = queue.new_command_buffer();
        let guard = EncoderEndGuard::new(command_buffer.new_compute_command_encoder());
        for (variant, selected) in variants.into_iter().zip(&outputs) {
            encode_topk(
                &kernels,
                guard.encoder(),
                &scores,
                selected,
                &scratch,
                count,
                keep,
                variant,
            )?;
        }
        guard.end();
        commit_and_wait(command_buffer)?;
        let want = read_u32_buffer(&outputs[0], keep + 16)?;
        assert!(want[..keep].windows(2).all(|pair| pair[0] < pair[1]));
        assert!(want[..keep].iter().all(|&i| (i as usize) < count));
        assert_eq!(&want[keep..], &sentinel[keep..]);
        for (variant, output) in variants.into_iter().zip(&outputs).skip(1) {
            let got = read_u32_buffer(output, keep + 16)?;
            assert_eq!(
                &got[keep..],
                &sentinel[keep..],
                "{variant:?} wrote past keep, {case}, count={count}, keep={keep}"
            );
            assert_eq!(got, want, "{variant:?}, {case}, count={count}, keep={keep}");
        }
        Ok(())
    };
    let mut rng = DeterministicF32::new(0x70_aabb);
    // Descending and ascending lengths expose stale histogram/count rows/state.
    // At capacity, slice prefixes span 256 groups. Short tails exercise inactive
    // SIMD lanes, while all-kept cases require a write from every valid lane.
    // The oracle compacts directly into the output across 1024-score slices;
    // it has no 512/1024 keep limit, so 3000/3000 is supported too.
    for (count, keep) in [
        (262_144, 512),
        (262_143, 1025),
        (65_536, 512),
        (28_750, 512),
        (8192, 512),
        (2053, 512),
        (513, 512),
        (512, 512),
        (33, 32),
        (7, 3),
        (1, 1),
        (1025, 1),
        (1024, 1024),
        (1025, 1025),
        (2048, 1024),
        (2053, 100),
        (4097, 1000),
        (3000, 3000),
        (1025, 512),
        (28_750, 512),
        (65_536, 512),
        (262_144, 262_144),
    ] {
        let mut ties = vec![1.0; count];
        if count > keep + 1 {
            for i in (0..count).step_by(3) {
                ties[i] = 0.25;
            }
        }
        // Strictly greater scores span the whole input, even after the earliest
        // threshold ties have been consumed. When above > 0, the last index
        // must still be kept, including with a single strictly greater score.
        let above = keep / 3;
        for i in 0..above {
            ties[count - 1 - i * (count - 1) / above] = 2.0;
        }
        let signed_zeros: Vec<f32> = (0..count)
            .map(|i| if i % 3 == 0 { -0.0 } else { 0.0 })
            .collect();
        let mut zero_threshold = signed_zeros.clone();
        if keep > 1 {
            zero_threshold[count - 1] = 1.0;
        }
        if keep > 2 {
            zero_threshold[count / 2] = 2.0;
        }
        // Cover all finite positive exponent/mantissa bits as well as the
        // concentrated exponents produced by the real indexer.
        let mut bits = 0x9137_421d_u32;
        let random_bits = (0..count)
            .map(|_| {
                bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f32::from_bits((bits & 0x7fff_ffff) % 0x7f80_0000)
            })
            .collect::<Vec<_>>();
        for (case, scores) in [
            ("random", rng.fill(count, 0.0, 3.0)),
            ("random_bits", random_bits),
            ("equal", vec![1.25; count]),
            ("threshold_ties", ties),
            ("zeros", vec![0.0; count]),
            ("signed_zeros", signed_zeros),
            ("zero_threshold", zero_threshold),
        ] {
            check(case, &scores, keep)?;
        }
    }
    // T = 1, with 200 ties spread through each of four 1024-score slices.
    // Five scores are > T, so keep=512 leaves r=507 of 800 ties: consume 200,
    // then 200, then only 107 in the third slice and none in the fourth. Scores
    // > T in the third/fourth slices and the final partial slice must survive.
    let mut ties = vec![0.25; 4097];
    for start in [0, 1024, 2048, 3072] {
        for i in 0..200 {
            ties[start + i * 5] = 1.0;
        }
        ties[start + 1023] = 2.0;
    }
    ties[4096] = 2.0;
    // Also end the quota exactly at a slice boundary and consume every tie.
    for keep in [6, 205, 405, 512, 805] {
        check("threshold_ties_across_slices", &ties, keep)?;
    }
    // Empty slices must not advance either prefix. Nonzero counts cross SIMD
    // lane/iteration boundaries in the scan of the preceding 256 slices.
    let mut sparse_ties = vec![0.25; capacity];
    for i in [
        31, 32, 1023, 1024, 32_767, 32_768, 131_072, 261_120, 262_143,
    ] {
        sparse_ties[i] = 1.0;
    }
    sparse_ties[30_720] = 2.0;
    sparse_ties[262_142] = 2.0;
    for keep in [1, 2, 3, 7, 10, 11] {
        check("sparse_threshold_ties_at_capacity", &sparse_ties, keep)?;
    }
    Ok(())
}

/// Resident QSA layer in the sparse regime, step by step against the CPU `qsa` over 200
/// tokens with a reduced budget (16 blocks of 4: sparse from 68 visible tokens)
/// and an indexer at real shapes (4 heads × 128, RoPE 64). Outputs within 1e-5;
/// a different GPU selection is only allowed if each swapped block has a
/// CPU score within 1e-5 of the score of the last retained block (near-tie).
#[test]
fn flash_next_qsa_sparse_steps_match_cpu_sequence() -> Result<()> {
    use super::attention::{IndexerDims, IndexerScratch, IndexerState, IndexerWeights, QsaSparse};
    use crate::decode_resident::{DecodeResidentState, KvFormat};
    use crate::qwen4_exp::attention::{
        block_scores, qsa, select_from_scores, QsaDims, QsaWeights as CpuQsa,
    };
    use crate::rope::inv_freq;
    let Some(executor) = executor()? else {
        return Ok(());
    };
    let arena = DecodeResidentState::new(executor.device().clone())?;
    let kernels = FlashNextKernels::new(executor.device())?;
    let (budget, compress, tokens) = (64_usize, 4_usize, oracle_steps(200));
    let dims = QsaDecodeDims {
        hidden: 512,
        heads: 4,
        kv_heads: 2,
        head_dim: 128,
        rotary_dim: 64,
        eps: 1.0e-6,
        dense_max: dense_max_visible(budget, compress),
        query_offset: 0,
        index_query_offset: 0,
    };
    let (q_dim, kv_dim, ihd, iheads) = (4 * 128, 2 * 128, 128, 4);
    let mut rng = DeterministicF32::new(0x5a_9e5e);
    let (q_gpu, q_w) = u8_weight(&executor, &mut rng, 2 * q_dim, dims.hidden, 0.06)?;
    let (k_gpu, k_w) = u8_weight(&executor, &mut rng, kv_dim, dims.hidden, 0.06)?;
    let (v_gpu, v_w) = u8_weight(&executor, &mut rng, kv_dim, dims.hidden, 0.06)?;
    let (o_gpu, o_w) = u8_weight(&executor, &mut rng, dims.hidden, q_dim, 0.04)?;
    let (iqk_gpu, iqk_w) = u8_weight(&executor, &mut rng, (iheads + 1) * ihd, dims.hidden, 0.06)?;
    let norms: Vec<Vec<f32>> = (0..4).map(|_| rng.fill(128, -0.3, 0.3)).collect();
    let x = rng.fill(tokens * dims.hidden, -1.0, 1.0);
    let cpu_w = CpuQsa {
        q_proj: q_w,
        k_proj: k_w,
        v_proj: v_w,
        o_proj: o_w,
        q_norm: norms[0].clone(),
        k_norm: norms[1].clone(),
        index_qk: iqk_w,
        index_q_norm: norms[2].clone(),
        index_k_norm: norms[3].clone(),
    };
    let cpu_dims = QsaDims {
        heads: 4,
        kv_heads: 2,
        head_dim: 128,
        rotary_dim: 64,
        rope_theta: 1.0e7,
        index_heads: iheads,
        index_head_dim: ihd,
        budget,
        compress,
        eps: 1.0e-6,
    };
    let input = Tensor::from_vec(vec![tokens, dims.hidden], x.clone())?;
    let expected = qsa(&input, &cpu_w, cpu_dims, None)?.output;
    let freqs = inv_freq(64, 1.0e7);
    let cpu_scores = block_scores(&input, &cpu_w, cpu_dims, &freqs)?;
    let cpu_selected = select_from_scores(&cpu_scores, cpu_dims);

    let one_plus = |w: &[f32]| -> Vec<f32> { w.iter().map(|v| 1.0 + v).collect() };
    let weights = QsaLayerWeights {
        q_proj: q_gpu,
        k_proj: k_gpu,
        v_proj: v_gpu,
        o_proj: o_gpu,
        q_norm: buffer(&executor, &one_plus(&norms[0])),
        k_norm: buffer(&executor, &one_plus(&norms[1])),
        freqs: buffer(&executor, &freqs),
        indexer: Some(IndexerWeights {
            qk_proj: iqk_gpu,
            q_norm: buffer(&executor, &one_plus(&norms[2])),
            k_norm: buffer(&executor, &one_plus(&norms[3])),
        }),
    };
    let scratch = qsa_scratch(&executor, dims, tokens);
    let state = IndexerState {
        pooled: zeros(&executor, (tokens / compress + 1) * ihd),
        raw: zeros(&executor, compress * ihd),
    };
    let keep = budget / compress;
    let indexer_scratch = IndexerScratch {
        qk: zeros(&executor, (iheads + 1) * ihd),
        q: zeros(&executor, iheads * ihd),
        scores: zeros(&executor, tokens / compress + 1),
        selected: executor.device().new_buffer(
            (keep * 4) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        ),
        topk: super::index_topk::TopkScratch::new(executor.device(), tokens / compress + 1),
    };
    let mut kv = arena.full_attention_with_format(tokens, 4, 2, 128, KvFormat::F32, None)?;
    let mut gathered =
        arena.full_attention_with_format(dims.dense_max, 4, 2, 128, KvFormat::F32, None)?;
    let queue = executor.device().new_command_queue();
    let (mut sparse_steps, mut justified) = (0, 0);
    for t in 0..tokens {
        let x_buf = buffer(&executor, &x[t * dims.hidden..(t + 1) * dims.hidden]);
        let out = zeros(&executor, dims.hidden);
        let command_buffer = queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encode_qsa(
            &arena,
            &kernels,
            &executor,
            encoder,
            &mut kv,
            &weights,
            &scratch,
            dims,
            Some(QsaSparse {
                weights: weights.indexer.as_ref().expect("invariant: indexer"),
                state: &state,
                scratch: &indexer_scratch,
                gathered: &mut gathered,
                allow_indexed: true,
                dims: IndexerDims {
                    heads: iheads,
                    head_dim: ihd,
                    compress,
                    keep,
                },
                skip_index_topk: false,
                forced: None,
            }),
            t,
            &x_buf,
            &out,
        )?;
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let complete = (t + 1) / compress;
        if complete > keep {
            sparse_steps += 1;
            let got: Vec<usize> =
                crate::metal_backend::read_u32_buffer(&indexer_scratch.selected, keep)?
                    .into_iter()
                    .map(|b| b as usize)
                    .collect();
            let want: Vec<usize> = cpu_selected[t][..keep * compress]
                .chunks_exact(compress)
                .map(|c| c[0] / compress)
                .collect();
            // GPU indexer scores against the CPU (same inputs within 1e-5).
            let gpu_scores = read_f32_buffer(&indexer_scratch.scores, complete)?;
            let (score_err, _) = relative_error(&gpu_scores, &cpu_scores[t]);
            assert!(score_err <= 1.0e-5, "scores step {t}: {score_err}");
            if got != want {
                let row = &cpu_scores[t];
                let threshold = want.iter().map(|&b| row[b]).fold(f32::INFINITY, f32::min);
                for b in got
                    .iter()
                    .filter(|b| !want.contains(b))
                    .chain(want.iter().filter(|b| !got.contains(b)))
                {
                    assert!(
                        (row[*b] - threshold).abs() <= 1.0e-5 * threshold.abs().max(1.0),
                        "step {t}: block {b} swapped outside a near-tie ({} against {threshold})",
                        row[*b]
                    );
                }
                justified += 1;
                continue;
            }
        }
        let got = read_f32_buffer(&out, dims.hidden)?;
        let want = &expected.data()[t * dims.hidden..(t + 1) * dims.hidden];
        let (err, max) = relative_error(&got, want);
        assert!(err <= 1.0e-5, "QSA step {t}: {err} (max {max})");
    }
    eprintln!("sparse regime: {sparse_steps} steps, {justified} selections justified by near-tie");
    assert!(
        sparse_steps > 100,
        "sparse regime too short: {sparse_steps}"
    );
    assert!(
        justified * 10 <= sparse_steps,
        "too many near-ties: {justified}"
    );
    Ok(())
}

/// Resident AR throughput after 32,768 tokens of context (frozen corpus
/// `SARAGOSSA_FLASH_NEXT_CORPUS`: `ids.u32` and `provenance.json`), sparse
/// QSA: a single replay of the context (without lm_head), resume point, then
/// `SARAGOSSA_FLASH_NEXT_BENCH_RUNS` repetitions (3) of 256 greedy steps
/// restored from that point. During the replay, every 4096 tokens, the
/// last QSA layer is probed: indexer scores recomputed on CPU
/// from its GPU queries and pooled keys (1e-5), selection identical to
/// `select_for_query` on these scores, and pooled keys of the block that just
/// completed recomputed from its raw keys (1e-5). Gate: ≥ 40 tok/s on
/// the slowest (256 / total duration). Idle machine.
#[test]
#[ignore = "throughput: real weights, idle machine"]
fn bench_resident_decode_after_32k_context() {
    use crate::qwen4_exp::attention::{
        pooled_block_keys, query_block_scores, select_for_query, QsaDims,
    };
    use crate::qwen_loader::qwen4_exp::{Qwen4ExpCheckpoint, Qwen4ExpLayerKind};
    use crate::rope::inv_freq;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let corpus = std::path::PathBuf::from(
        std::env::var_os("SARAGOSSA_FLASH_NEXT_CORPUS")
            .expect("invariant: SARAGOSSA_FLASH_NEXT_CORPUS required"),
    );
    let runs: usize = crate::runtime_flags::env_var("SARAGOSSA_FLASH_NEXT_BENCH_RUNS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    assert!(
        runs > 0,
        "SARAGOSSA_FLASH_NEXT_BENCH_RUNS must be at least 1"
    );
    let ids: Vec<usize> = std::fs::read(corpus.join("ids.u32"))
        .expect("invariant: corpus")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().expect("invariant: 4 bytes")) as usize)
        .collect();
    let (context, generated) = (32_768, 256);
    assert!(ids.len() >= context, "corpus of {} tokens", ids.len());
    let ckpt = Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint");
    let c = ckpt.config.clone();
    let probe_layer = c
        .layer_kinds
        .iter()
        .rposition(|k| *k == Qwen4ExpLayerKind::Full)
        .expect("invariant: a QSA layer");
    let d = QsaDims {
        heads: c.heads,
        kv_heads: c.kv_heads,
        head_dim: c.head_dim,
        rotary_dim: c.rotary_dim,
        rope_theta: c.rope_theta,
        index_heads: c.indexer_heads,
        index_head_dim: c.indexer_head_dim,
        budget: c.indexer_budget,
        compress: c.indexer_compress,
        eps: c.rms_eps,
    };
    let freqs = inv_freq(c.rotary_dim, c.rope_theta as f32);
    let k_norm = ckpt
        .floats(&format!(
            "{}self_attn.indexer.k_layernorm.weight",
            Qwen4ExpCheckpoint::layer_prefix(probe_layer)
        ))
        .expect("invariant: k_layernorm");
    let q_norm = ckpt
        .floats(&format!(
            "{}self_attn.indexer.q_layernorm.weight",
            Qwen4ExpCheckpoint::layer_prefix(probe_layer)
        ))
        .expect("invariant: q_layernorm");
    let mut session = FlashNextSession::open(
        ckpt,
        context + generated,
        Some(&crate::MemoryGuard::process()),
    )
    .expect("invariant: session");
    let started = std::time::Instant::now();
    let mut probes = 0;
    let mut worst_q = 0.0_f64;
    for (t, &token) in ids[..context - 1].iter().enumerate() {
        let probe = t > 2051 && (t + 1) % 4096 == 0;
        if !probe {
            session.replay(token).expect("invariant: replay");
            continue;
        }
        // Probed step: t ≡ 3 (mod 4), block t/4 has just completed.
        let out = session
            .step(token, false, true)
            .expect("invariant: probed step");
        let (blocks, scores) = out.qsa.expect("invariant: QSA")[probe_layer]
            .clone()
            .expect("invariant: sparse regime");
        let complete = (t + 1) / d.compress;
        let probe_data = session
            .indexer_probe(probe_layer, complete)
            .expect("invariant: probe");
        let (q, pooled, raw) = (&probe_data.q, &probe_data.pooled, &probe_data.raw);
        // Indexer queries: q_layernorm (1+w) then RoPE at position t, on CPU.
        let ihd = d.index_head_dim;
        let mut cpu_q = crate::qwen4_exp::math::rms_norm_1p(
            &probe_data.qk[..d.index_heads * ihd],
            ihd,
            ihd,
            &q_norm,
            d.eps,
        );
        for head in cpu_q.chunks_exact_mut(ihd) {
            crate::qwen4_exp::math::rope_in_place(head, &freqs, t);
        }
        let (q_err, _) = relative_error(q, &cpu_q);
        worst_q = worst_q.max(q_err);
        assert!(q_err <= 1.0e-5, "token {t}: indexer queries (RoPE) {q_err}");
        let cpu_scores = query_block_scores(q, pooled, complete, d);
        let (err, _) = relative_error(&scores, &cpu_scores);
        assert!(err <= 1.0e-5, "token {t}: indexer scores {err}");
        let tokens = select_for_query(&scores, t + 1, d);
        let mut want: Vec<u32> = tokens[..d.budget]
            .chunks_exact(d.compress)
            .map(|c| (c[0] / d.compress) as u32)
            .collect();
        want.sort_unstable();
        let mut got = blocks.clone();
        got.sort_unstable();
        assert_eq!(got, want, "token {t}: selection");
        // Completed block: mean, k_layernorm and RoPE at position 4·b recomputed.
        let block = complete - 1;
        let mut raw_seq = vec![0.0_f32; complete * d.compress * d.index_head_dim];
        raw_seq[block * d.compress * d.index_head_dim..].copy_from_slice(raw);
        let cpu_pooled = pooled_block_keys(&raw_seq, complete, &k_norm, d, &freqs);
        let range = block * d.index_head_dim..complete * d.index_head_dim;
        let (err, _) = relative_error(&pooled[range.clone()], &cpu_pooled[range]);
        assert!(
            err <= 1.0e-5,
            "token {t}: pooled key of block {block} {err}"
        );
        probes += 1;
    }
    let mut next = session
        .step(ids[context - 1], false, false)
        .expect("invariant: last token of the context")
        .argmax as usize;
    eprintln!(
        "replay of {context} tokens in {:.0} s, {probes} indexer probes conforming \
         (max query gap after RoPE {worst_q:.2e})",
        started.elapsed().as_secs_f64()
    );
    let point = session
        .checkpoint(Some(&crate::MemoryGuard::process()))
        .expect("invariant: resume point");
    let first = next;
    let pct = |v: &[f64], q: f64| {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * q).round() as usize]
    };
    let mut slowest = f64::INFINITY;
    for run in 0..runs {
        session.restore(&point).expect("invariant: resume");
        next = first;
        let mut walls = Vec::with_capacity(generated);
        let started = std::time::Instant::now();
        for _ in 0..generated {
            let step = std::time::Instant::now();
            next = session
                .step(next, false, false)
                .expect("invariant: decode")
                .argmax as usize;
            walls.push(step.elapsed().as_secs_f64() * 1e3);
        }
        let throughput = generated as f64 / started.elapsed().as_secs_f64();
        slowest = slowest.min(throughput);
        eprintln!(
            "repetition {run}: {throughput:.1} tok/s ({generated} tokens / total duration); \
             per-step median {:.2} ms, p10 {:.2}, p90 {:.2}, max {:.2}",
            pct(&walls, 0.5),
            pct(&walls, 0.1),
            pct(&walls, 0.9),
            pct(&walls, 1.0)
        );
    }
    eprintln!("40 tok/s gate at 32k: slowest repetition at {slowest:.1} tok/s");
    assert!(slowest.is_finite(), "throughput not measured: {slowest}");
    assert!(
        slowest >= 40.0,
        "throughput gate red: {slowest:.1} tok/s < 40"
    );
}

/// Truncation of the MTP history: a history overflow is reported
/// before the missing snapshot; a failed restore copy of the raw keys
/// invalidates the session (length already reduced): truncation, even at
/// unchanged length, snapshot, MTP step and trunk step are refused until
/// a `reset`, which rehabilitates it.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR"]
fn mtp_failed_raw_restore_poisons_session() {
    use super::session::MtpInput;
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let mut session = FlashNextSession::open(
        Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"),
        64,
        Some(&crate::MemoryGuard::process()),
    )
    .expect("invariant: session");
    let h = vec![0.0; session.hc_width()];
    let append = |session: &mut FlashNextSession, count: usize| {
        for token in 0..count {
            session
                .mtp_step(MtpInput::Host(&h), token + 1, false, false)
                .expect("invariant: MTP step");
        }
    };
    // 6 rows: current block non-empty (compress = 4), truncating to 6
    // therefore requires the restore, where the failure is injected.
    append(&mut session, 6);
    session.mtp_snapshot_raw().expect("invariant: snapshot");
    append(&mut session, 2);
    let overflow = session.mtp_truncate(9).expect_err("invariant: overflow");
    assert!(overflow.to_string().contains("beyond"), "{overflow}");
    session.fail_mtp_raw_restore = true;
    let failed = session
        .mtp_truncate(6)
        .expect_err("invariant: injected failure");
    session.fail_mtp_raw_restore = false;
    assert!(failed.to_string().contains("injected"), "{failed}");
    assert_eq!(
        session.mtp_rows(),
        Some(6),
        "length reduced before the copy"
    );
    assert!(
        session.mtp_truncate(6).is_err(),
        "truncation at unchanged length"
    );
    assert!(session.mtp_snapshot_raw().is_err(), "snapshot");
    assert!(
        session
            .mtp_step(MtpInput::Host(&h), 1, false, false)
            .is_err(),
        "MTP step"
    );
    assert!(session.step(1, false, false).is_err(), "trunk step");
    session.reset().expect("invariant: reset");
    session
        .step(1, false, false)
        .expect("invariant: step after reset");
    assert_eq!(session.mtp_rows(), Some(0), "MTP history reset to zero");
}

/// Maximum capacity (262,144 tokens): the session opens under the memory
/// guard, its allocations (states, f32 KV, pooled keys, compact KV, scratch,
/// plus the scratch of the first step) stay under `session_state_bytes`, and a
/// step runs. The memory peak is read with `/usr/bin/time -l`. Filling
/// to 256k requires the resident prefill (next step).
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR"]
fn resident_session_allocates_max_capacity() {
    use super::session::{session_state_bytes, MAX_CAPACITY};
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let config = Qwen4ExpCheckpoint::open(&dir)
        .expect("invariant: checkpoint")
        .config;
    let mut session = FlashNextSession::open(
        Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"),
        MAX_CAPACITY,
        Some(&crate::MemoryGuard::process()),
    )
    .expect("invariant: 256k session");
    let before = session.device_allocated_bytes();
    session
        .step(0, false, false)
        .expect("invariant: first step");
    // MTP head: one step (lazy scratch of the layer and of lm_head).
    if session.mtp_rows().is_some() {
        session
            .mtp_step(
                super::session::MtpInput::Host(&vec![0.0; config.hc_width()]),
                0,
                false,
                false,
            )
            .expect("invariant: first MTP step");
        // Account for the row trunk and head scratch retained by the executor
        // at every batch length, as well as all seven rollback captures.
        session.verify_batched = Some(true);
        for rows in 2..=super::session::VERIFY_ROWS {
            session
                .verify(&[0; super::session::VERIFY_ROWS][..rows])
                .expect("invariant: batched verification at each length");
            session.accept(0).expect("invariant: rollback to first row");
        }
    }
    let lazy = session.device_allocated_bytes().saturating_sub(before);
    let used = session.owned_state_bytes() + lazy;
    let budget = session_state_bytes(&config, MAX_CAPACITY);
    // Resume point (MTP included): accepted under the process guard,
    // refused under a ceiling below its copies.
    session
        .checkpoint(Some(&crate::MemoryGuard::process()))
        .expect("invariant: resume point under the guard");
    let tiny = crate::MemoryGuard::from_limits(
        true,
        crate::memory_guard::MemoryLimits {
            static_cap: Some(1),
            host_memory: None,
            headroom_bytes: 0,
            metal_cap: None,
        },
        std::sync::Arc::new(|| Some(0)),
    );
    assert!(
        session.checkpoint(Some(&tiny)).is_err(),
        "resume point accepted under a ceiling of 1 byte"
    );
    eprintln!(
        "session {MAX_CAPACITY} tokens: {:.2} GB allocated outside weights ({:.1} MB at the first step), budget {:.2} GB",
        used as f64 / 1e9,
        lazy as f64 / 1e6,
        budget as f64 / 1e9
    );
    assert!(used <= budget, "allocations {used} > budget {budget}");
}

/// Resident Flash-Next RoPE (`encode_norm_rope`: attention q/k and
/// indexer queries) against CPU `rms_norm_1p` + `rope_in_place` at
/// long positions: the angle `position·inv_freq` must stay exact to 1e-5
/// up to 262,143. The frozen copy of the old arena kernel (fast-math,
/// `position / pow`) serves as witness: it exceeds 1e-4 from 32k.
#[test]
fn flash_next_rope_decode_matches_cpu_at_long_positions() -> Result<()> {
    use super::attention::encode_norm_rope;
    use crate::qwen4_exp::math::{rms_norm_1p, rope_in_place};
    use crate::rope::inv_freq;
    let Some(executor) = executor()? else {
        return Ok(());
    };
    let legacy = crate::decode_resident::kernels::compile_kernel(
        executor.device(),
        crate::decode_resident::tests::LEGACY_ROPE_DECODE_KERNEL,
        "rms_norm_rope_heads_decode_f32",
    )?;
    let kernels = FlashNextKernels::new(executor.device())?;
    let queue = executor.device().new_command_queue();
    let mut report = Vec::new();
    // Indexer (4 × 128) then attention (24 × 256), RoPE over 64 dimensions.
    for (heads, d) in [(4_usize, 128_usize), (24, 256)] {
        let (rotary, theta) = (64_usize, 1.0e7_f32);
        let mut rng = DeterministicF32::new(0x20e);
        let x = rng.fill(heads * d, -1.0, 1.0);
        let w = rng.fill(d, -0.3, 0.3);
        let gains: Vec<f32> = w.iter().map(|v| 1.0 + v).collect();
        let freqs = inv_freq(rotary, theta);
        let (x_buf, gains_buf, freqs_buf) = (
            buffer(&executor, &x),
            buffer(&executor, &gains),
            buffer(&executor, &freqs),
        );
        for position in [5_usize, 2051, 32_767, 131_071, 262_143] {
            let (out, witness) = (zeros(&executor, heads * d), zeros(&executor, heads * d));
            let command_buffer = queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encode_norm_rope(
                &kernels, encoder, &x_buf, &gains_buf, &freqs_buf, &out, heads, d, rotary,
                position, 1.0e-6,
            )?;
            // Witness: old kernel, `frequency_dim` passed in bytes (slot 5).
            encoder.set_compute_pipeline_state(&legacy);
            encoder.set_buffer(0, Some(&x_buf), 0);
            encoder.set_buffer(1, Some(&gains_buf), 0);
            encoder.set_buffer(2, Some(&witness), 0);
            super::set_value(
                encoder,
                3,
                &[heads as u32, d as u32, rotary as u32, position as u32],
            );
            super::set_value(encoder, 4, &[1.0e-6_f32, theta]);
            super::set_value(encoder, 5, &(rotary as u32));
            encoder.dispatch_thread_groups(
                metal::MTLSize::new(heads as u64, 1, 1),
                metal::MTLSize::new(256, 1, 1),
            );
            encoder.end_encoding();
            commit_and_wait(command_buffer)?;
            let mut want = rms_norm_1p(&x, d, d, &w, 1.0e-6);
            for head in want.chunks_exact_mut(d) {
                rope_in_place(head, &freqs, position);
            }
            let (err, _) = relative_error(&read_f32_buffer(&out, heads * d)?, &want);
            let (arena_err, _) = relative_error(&read_f32_buffer(&witness, heads * d)?, &want);
            report.push((d, position, err, arena_err));
        }
    }
    eprintln!(
        "resident RoPE against CPU (d, position, Flash-Next gap, frozen witness gap): {report:?}"
    );
    for (d, position, err, _) in &report {
        assert!(*err <= 1.0e-5, "d {d}, position {position} : {err}");
    }
    // The witness shows that the test discriminates the imprecise angle.
    assert!(
        report.iter().any(|r| r.3 > 1.0e-4),
        "the frozen witness no longer deviates at long positions"
    );
    Ok(())
}

/// Tensor of a safetensors golden: `(shape, bytes)`.
fn golden_tensor(path: &std::path::Path, name: &str) -> (Vec<usize>, Vec<u8>) {
    let header = crate::qwen_loader::read_shard_header(path).expect("invariant: golden readable");
    let entry = header
        .tensors
        .get(name)
        .unwrap_or_else(|| panic!("golden without {name}"));
    let mut bytes = vec![0_u8; entry.data_offsets[1] - entry.data_offsets[0]];
    crate::safetensor::pread_exact(
        &std::fs::File::open(path).expect("invariant: golden"),
        &mut bytes,
        header.data_start + entry.data_offsets[0] as u64,
    )
    .expect("invariant: lecture golden");
    (entry.shape.clone(), bytes)
}

fn golden_f32(path: &std::path::Path, name: &str) -> Vec<f32> {
    golden_tensor(path, name)
        .1
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn golden_i64(path: &std::path::Path, name: &str) -> Vec<usize> {
    golden_tensor(path, name)
        .1
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().expect("invariant: 8 bytes")) as usize)
        .collect()
}

/// Comparison to a golden: equal lengths and finite values required
/// ([`finite_relative_error`]), NaN otherwise.
fn golden_error(got: &[f32], want: &[f32]) -> f64 {
    if got.len() != want.len() {
        return f64::NAN;
    }
    finite_relative_error(got, want)
}

/// N2 of the resident MTP head against the CPU head (`qwen4_exp/mtp.rs`), over
/// the 4095 pairs `(h_t, tok_{t+1})` of `mtp_golden.safetensors` (of which 2044
/// in the sparse QSA regime, boundaries 2047-2052 included). Each GPU row starts
/// from the same `h` as the CPU: the layer is re-anchored by construction.
///
/// - Gates against the CPU, at each row: fc input and hc output ≤ 1e-4,
///   scores ≤ 1e-5, selection swaps justified at 2e-5, routing at the
///   pair at the threshold (margin ≤ 1e-5), finite values; logits at the
///   frozen positions: KL ≤ 1e-3, returned argmax identical except near-ties ≤ 1e-5.
/// - Triangulation with transformers at the frozen positions: hc output
///   (1e-4), scores (1e-4 relative to `1 + |torch|`), selection and routing
///   justified by the torch margins (1e-5).
/// - Agreement of the draft with the trunk argmax (long golden) ≥ ½.
/// - Mutations (red): doubled or missing input gains, shifted pairs,
///   permuted streams, shifted queries alone (attention, indexer),
///   frozen history, expert, block; doubled gain also against transformers
///   (an error common to CPU and GPU stays visible there).
/// - Resume: resume point, stray drafts across a block
///   boundary, restore, then exact continuation.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4EXP_GOLDEN"]
fn n2_resident_mtp_head_matches_cpu() {
    use super::session::MtpInput;
    use crate::qwen4_exp::Qwen4ExpReference;
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let Some(golden_dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN") else {
        return;
    };
    let golden = golden_dir.join("mtp_golden.safetensors");
    let next = golden_i64(&golden, "mtp_next_ids");
    let positions = golden_i64(&golden, "mtp_positions");
    let h = golden_f32(&golden, "mtp_h");
    let rows = next.len();
    let reference =
        Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"));
    let config = reference.checkpoint().config.clone();
    let (width, vocab, keep, compress, top_k) = (
        config.hc_width(),
        config.vocab,
        reference.budget_blocks(),
        reference.compress(),
        config.top_k,
    );
    let sparse_start = dense_max_visible(keep * compress, compress);
    // Shapes: 4095 pairs, positions in the history, boundaries covered.
    assert_eq!(rows, 4095, "paires MTP");
    assert_eq!(h.len(), rows * width, "h MTP");
    assert!(!positions.is_empty() && positions.iter().all(|&p| p < rows));
    let shape = |name: &str| golden_tensor(&golden, name).0;
    assert_eq!(shape("mtp_h"), vec![rows, width], "mtp_h shape");
    assert_eq!(
        shape("mtp_input"),
        vec![positions.len(), width],
        "mtp_input shape"
    );
    assert_eq!(
        shape("mtp_output"),
        vec![positions.len(), width],
        "mtp_output shape"
    );
    assert_eq!(
        shape("routing.0"),
        vec![rows, config.top_k],
        "routing shape"
    );
    assert_eq!(
        shape("router_logits.0"),
        vec![rows, config.experts],
        "router logits shape"
    );
    // Sparse regime boundary among the frozen logit positions.
    assert!(
        positions
            .iter()
            .any(|&p| p + 1 >= dense_max_visible(keep * compress, compress) && p < rows),
        "no frozen position in the sparse regime"
    );
    assert!(rows > sparse_start + 4, "sparse regime not covered");
    let started = std::time::Instant::now();
    let h_tensor = Tensor::from_vec(vec![rows, width], h.clone()).expect("invariant: forme");
    let x = reference
        .mtp_input(&h_tensor, &next)
        .expect("invariant: CPU MTP input");
    let cpu = reference
        .mtp_layer(&x, None, None)
        .expect("invariant: CPU MTP layer");
    let trace = cpu.qsa.as_ref().expect("invariant: trace QSA");
    let picked: Vec<f32> = positions
        .iter()
        .flat_map(|&p| {
            cpu.hidden.data()[p * width..(p + 1) * width]
                .iter()
                .copied()
        })
        .collect();
    let cpu_logits = reference
        .logits(
            &reference
                .mtp_head(
                    &Tensor::from_vec(vec![positions.len(), width], picked)
                        .expect("invariant: rows"),
                )
                .expect("invariant: mixer MTP"),
        )
        .expect("invariant: logits MTP CPU");
    eprintln!(
        "CPU MTP reference: {rows} pairs in {:.0} s",
        started.elapsed().as_secs_f64()
    );
    let cpu_row = |j: usize| &cpu.hidden.data()[j * width..(j + 1) * width];
    let mut session = FlashNextSession::open(
        Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"),
        rows,
        Some(&crate::MemoryGuard::process()),
    )
    .expect("invariant: session");

    // Native pass, one history row per pair.
    let (mut in_err, mut out_err, mut score_err, mut kl_max) = (0.0_f64, 0.0, 0.0, 0.0_f64);
    let (mut sel_swaps, mut sel_bad, mut route_swaps, mut route_bad, mut argmax_bad) =
        (0, 0, 0, 0, 0);
    let (mut gpu_out, mut gpu_in, mut gpu_routing, mut gpu_qsa, mut drafts) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for j in 0..rows {
        let at = positions.iter().position(|&p| p == j);
        let step = session
            .mtp_step(
                MtpInput::Host(&h[j * width..(j + 1) * width]),
                next[j],
                at.is_some(),
                true,
            )
            .expect("invariant: MTP step");
        in_err = nan_max(
            in_err,
            golden_error(&step.input, &x.data()[j * width..(j + 1) * width]),
        );
        let hidden = step.hidden.expect("invariant: hc output");
        out_err = nan_max(out_err, golden_error(&hidden, cpu_row(j)));
        let mut routing: Vec<usize> = step
            .routing
            .expect("invariant: routing")
            .into_iter()
            .map(|e| e as usize)
            .collect();
        routing.sort_unstable();
        if routing != cpu.routing[j] {
            route_swaps += 1;
            let (kth, next_e) = cpu.routing_boundary[j];
            let pair = routing
                .iter()
                .filter(|e| !cpu.routing[j].contains(e))
                .eq([&next_e])
                && cpu.routing[j]
                    .iter()
                    .filter(|e| !routing.contains(e))
                    .eq([&kth]);
            if !(pair && cpu.routing_margins[j] <= ANCHORED_TIE) {
                route_bad += 1;
            }
        }
        let qsa = step.qsa.map(|(blocks, scores)| {
            let mut blocks: Vec<usize> = blocks.into_iter().map(|b| b as usize).collect();
            blocks.sort_unstable();
            (blocks, scores)
        });
        match &qsa {
            Some((blocks, scores)) => {
                score_err = nan_max(score_err, score_error(scores, &trace.scores[j], keep));
                let want = trace_blocks(trace, j, keep, compress).unwrap_or_default();
                if *blocks != want {
                    sel_swaps += 1;
                    if !swap_justified(&trace.scores[j], &want, blocks, keep, ANCHORED_SWAP_TIE) {
                        sel_bad += 1;
                    }
                }
            }
            None if trace.scores[j].len() > keep => sel_bad += 1,
            None => {}
        }
        if let Some(i) = at {
            let got = step.logits.expect("invariant: logits");
            let want = &cpu_logits.data()[i * vocab..(i + 1) * vocab];
            let kl = if got.len() == vocab && got.iter().all(|v| v.is_finite()) {
                kl_logits(want, &got)
            } else {
                f64::NAN
            };
            kl_max = nan_max(kl_max, kl);
            let top = want
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                .map(|(t, _)| t)
                .expect("invariant: vocabulary");
            let gpu_top = step.argmax as usize;
            if gpu_top != top {
                let max = want[top];
                let sum: f64 = want.iter().map(|&v| f64::from(v - max).exp()).sum();
                let gap = (1.0 - f64::from(want[gpu_top] - max).exp()) / sum;
                if !within(gap, 1.0e-5) {
                    argmax_bad += 1;
                }
            }
            gpu_out.extend_from_slice(&hidden);
            gpu_in.extend_from_slice(&step.input);
            gpu_routing.push(routing);
            gpu_qsa.push(qsa);
            drafts.push(gpu_top);
        }
    }

    // Triangulation with transformers at the frozen positions.
    let torch_err = golden_error(&gpu_out, &golden_f32(&golden, "mtp_output"));
    let torch_in_err = golden_error(&gpu_in, &golden_f32(&golden, "mtp_input"));
    let torch_ids = golden_i64(&golden, "routing.0");
    let torch_logits = golden_f32(&golden, "router_logits.0");
    let experts = config.experts;
    let torch_scores = {
        let flat = golden_f32(&golden, "qsa_scores.0");
        let offsets = golden_i64(&golden, "qsa_offsets.0");
        offsets
            .windows(2)
            .map(|w| flat[w[0]..w[1]].to_vec())
            .collect::<Vec<_>>()
    };
    let (mask_shape, mask) = golden_tensor(&golden, "qsa_mask.0");
    assert_eq!(mask_shape, vec![rows, rows], "masque torch");
    let (mut torch_route_bad, mut torch_sel_bad, mut torch_score_err) = (0, 0, 0.0_f64);
    for (i, &p) in positions.iter().enumerate() {
        // Routing: gap justified by the torch probability margin at the threshold.
        let logits_p = &torch_logits[p * experts..(p + 1) * experts];
        let max = logits_p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = logits_p.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = exp.iter().sum();
        let probs: Vec<f32> = exp.iter().map(|v| v / sum).collect();
        let mut torch_set: Vec<usize> = torch_ids[p * top_k..(p + 1) * top_k].to_vec();
        torch_set.sort_unstable();
        if gpu_routing[i] != torch_set {
            // Each swapped expert must be at the torch top-k threshold.
            let mut sorted = probs.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let threshold = sorted[top_k - 1];
            let swapped = gpu_routing[i]
                .iter()
                .filter(|e| !torch_set.contains(e))
                .chain(torch_set.iter().filter(|e| !gpu_routing[i].contains(e)));
            if !swapped.into_iter().all(|&e| {
                within(probs[e] - threshold, 1.0e-5) && within(threshold - probs[e], 1.0e-5)
            }) {
                torch_route_bad += 1;
            }
        }
        // Indexer scores and selection against torch.
        if let Some((blocks, scores)) = &gpu_qsa[i] {
            let ts = &torch_scores[p];
            if ts.len() != scores.len() {
                torch_score_err = f64::NAN;
            }
            for (g, t) in scores.iter().zip(ts) {
                torch_score_err =
                    nan_max(torch_score_err, f64::from((g - t).abs() / (1.0 + t.abs())));
            }
            let torch_blocks: Vec<usize> = (0..ts.len())
                .filter(|&b| mask[p * rows + b * compress] != 0)
                .collect();
            if *blocks != torch_blocks && !swap_justified(ts, &torch_blocks, blocks, keep, 1.0e-5) {
                torch_sel_bad += 1;
            }
        }
    }
    // Draft agreement (row p, predicts tok_{p+2}) with the trunk argmax.
    let long = golden_dir.join("long.safetensors");
    let trunk_positions = golden_i64(&long, "logit_positions");
    let trunk = golden_f32(&long, "logits");
    let (mut agree, mut denominator) = (0, 0);
    for (i, &p) in positions.iter().enumerate() {
        if let Some(k) = trunk_positions.iter().position(|&t| t == p + 1) {
            denominator += 1;
            let row = &trunk[k * vocab..(k + 1) * vocab];
            let top = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                .map(|(t, _)| t)
                .expect("invariant: vocabulary");
            agree += usize::from(drafts[i] == top);
        }
    }
    eprintln!(
        "resident MTP: input {in_err:.2e}, output {out_err:.2e}, scores {score_err:.2e}, \
         selections ≠ {sel_swaps} (unjustified {sel_bad}), routings ≠ {route_swaps} \
         (unjustified {route_bad}), max KL {kl_max:.2e}, unjustified argmax {argmax_bad}; \
         transformers: input {torch_in_err:.2e}, output {torch_err:.2e}, scores {torch_score_err:.2e}, unjustified routings \
         {torch_route_bad}, unjustified selections {torch_sel_bad}; agreement with \
         the trunk {agree}/{denominator}"
    );
    let green = within(in_err, ANCHORED_OUTPUT_TOL)
        && within(out_err, ANCHORED_OUTPUT_TOL)
        && within(score_err, f64::from(ANCHORED_TIE))
        && within(kl_max, 1.0e-3)
        && within(torch_err, ANCHORED_OUTPUT_TOL)
        && within(torch_in_err, ANCHORED_OUTPUT_TOL)
        && within(torch_score_err, 1.0e-4)
        && sel_bad == 0
        && route_bad == 0
        && argmax_bad == 0
        && torch_route_bad == 0
        && torch_sel_bad == 0
        && denominator > 0
        && 2 * agree >= denominator;

    // Mutations, on the same reset session: `hook(session, j)` before
    // each step, input `(h_j, tok)` possibly altered by `pair(j)`.
    type Hook<'a> = &'a dyn Fn(&mut FlashNextSession, usize);
    type Pair<'a> = &'a dyn Fn(usize) -> (Vec<f32>, usize);
    let plain = |j: usize| (h[j * width..(j + 1) * width].to_vec(), next[j]);
    // Each mutation is judged by the gate of the observable it touches:
    // `Watch::Output` (hc output, 1e-4), `Watch::Scores` (indexer scores
    // against the CPU, 1e-5, with a mutated gap of at least 2 × the gate) or
    // `Watch::Selection` (top-512 flipped outside a near-tie). The three
    // measurements are published for each mutation.
    #[derive(Clone, Copy, PartialEq)]
    enum Watch {
        Output,
        Scores,
        Selection,
    }
    struct Mutated {
        output: f64,
        scores: f64,
        selection_bad: usize,
        /// Malformed selections (duplicates, out of bounds, size ≠ keep) or
        /// non-finite scores: a flip is not proven by these.
        malformed: usize,
        sparse_rows: usize,
        torch: f64,
    }
    let run = |session: &mut FlashNextSession,
               label: &str,
               steps: usize,
               watch: Watch,
               hook: Hook<'_>,
               pair: Pair<'_>|
     -> Mutated {
        session.reset().expect("invariant: reset");
        let mut m = Mutated {
            output: 0.0,
            scores: 0.0,
            selection_bad: 0,
            malformed: 0,
            sparse_rows: 0,
            torch: 0.0,
        };
        let mut torch = Vec::new();
        for j in 0..steps {
            hook(session, j);
            let (hj, tok) = pair(j);
            let step = session
                .mtp_step(MtpInput::Host(&hj), tok, false, true)
                .expect("invariant: mutated step");
            let hidden = step.hidden.expect("invariant: hc output");
            m.output = nan_max(m.output, golden_error(&hidden, cpu_row(j)));
            if let Some((blocks, scores)) = step.qsa {
                m.sparse_rows += 1;
                m.scores = nan_max(m.scores, score_error(&scores, &trace.scores[j], keep));
                let mut blocks: Vec<usize> = blocks.into_iter().map(|b| b as usize).collect();
                blocks.sort_unstable();
                let well_formed = blocks.len() == keep
                    && blocks.windows(2).all(|w| w[0] < w[1])
                    && blocks.last().is_some_and(|&b| b < scores.len())
                    && scores.iter().all(|v| v.is_finite());
                if !well_formed {
                    m.malformed += 1;
                }
                let want = trace_blocks(trace, j, keep, compress).unwrap_or_default();
                if well_formed
                    && blocks != want
                    && !swap_justified(&trace.scores[j], &want, &blocks, keep, ANCHORED_SWAP_TIE)
                {
                    m.selection_bad += 1;
                }
            }
            if positions.contains(&j) {
                torch.extend_from_slice(&hidden);
            }
        }
        session.set_query_offsets(0, 0);
        let n = torch.len() / width;
        m.torch = golden_error(&torch, &golden_f32(&golden, "mtp_output")[..n * width]);
        eprintln!(
            "mutation {label}: output {:.2e}, scores {:.2e} (native {score_err:.2e}), \
             unjustified selections {} (malformed {}) over {} sparse rows",
            m.output, m.scores, m.selection_bad, m.malformed, m.sparse_rows
        );
        let detected = match watch {
            Watch::Output => !within(m.output, ANCHORED_OUTPUT_TOL),
            Watch::Scores => {
                m.sparse_rows > 0
                    && m.scores.is_finite()
                    && m.scores >= 2.0 * f64::from(ANCHORED_TIE)
            }
            Watch::Selection => m.selection_bad > 0 && m.malformed == 0,
        };
        assert!(detected, "mutation {label} not detected");
        m
    };
    let gains = |session: &FlashNextSession| {
        let (e, hd) = session.mtp_norm_buffers().expect("invariant: MTP head");
        (
            read_f32_buffer(e, config.hidden).expect("invariant: gains"),
            read_f32_buffer(hd, width).expect("invariant: gains"),
        )
    };
    let (gain_e, gain_h) = gains(&session);
    let set_gains = |session: &FlashNextSession, e: &[f32], hd: &[f32]| {
        let (eb, hb) = session.mtp_norm_buffers().expect("invariant: MTP head");
        crate::metal_backend::write_f32_buffer(eb, e).expect("invariant: write");
        crate::metal_backend::write_f32_buffer(hb, hd).expect("invariant: write");
    };
    let doubled = |w: &[f32]| w.iter().map(|v| 2.0 * v + 1.0).collect::<Vec<_>>();
    let probe = 64;
    let none: Hook<'_> = &|_, _| {};
    let torch_doubled = run(
        &mut session,
        "doubled gain (stream)",
        probe,
        Watch::Output,
        &|s, j| {
            if j == 0 {
                set_gains(s, &gain_e, &doubled(&gain_h));
            }
        },
        &plain,
    );
    assert!(
        !within(torch_doubled.torch, ANCHORED_OUTPUT_TOL),
        "doubled gain invisible against transformers ({:.2e})",
        torch_doubled.torch
    );
    run(
        &mut session,
        "missing gain (stream)",
        probe,
        Watch::Output,
        &|s, j| {
            if j == 0 {
                set_gains(s, &gain_e, &vec![0.0; width]);
            }
        },
        &plain,
    );
    run(
        &mut session,
        "doubled gain (embedding)",
        probe,
        Watch::Output,
        &|s, j| {
            if j == 0 {
                set_gains(s, &doubled(&gain_e), &gain_h);
            }
        },
        &plain,
    );
    set_gains(&session, &gain_e, &gain_h);
    run(
        &mut session,
        "shifted pairs",
        probe,
        Watch::Output,
        none,
        &|j| (h[j * width..(j + 1) * width].to_vec(), next[j + 1]),
    );
    run(
        &mut session,
        "permuted streams",
        probe,
        Watch::Output,
        none,
        &|j| {
            let mut hj = h[j * width..(j + 1) * width].to_vec();
            hj.rotate_left(config.hidden);
            (hj, next[j])
        },
    );
    run(
        &mut session,
        "shifted attention queries",
        probe,
        Watch::Output,
        &|s, j| {
            if j == 0 {
                s.set_query_offsets(1, 0);
            }
        },
        &plain,
    );
    let b_row = sparse_start + 4;
    // Indexer queries alone shifted, over 256 sparse rows: by one
    // position (scores, gate 1e-5 unchanged), then by 1024 positions (the
    // top-512 flips, selection gate).
    let index_rows = sparse_start + 256;
    let shifted = run(
        &mut session,
        "indexer queries shifted by one position",
        index_rows,
        Watch::Scores,
        &|s, j| {
            if j == 0 {
                s.set_query_offsets(0, 1);
            }
        },
        &plain,
    );
    assert!(
        shifted.sparse_rows >= 200,
        "sparse rows probed: {}",
        shifted.sparse_rows
    );
    run(
        &mut session,
        "indexer queries shifted by 1024 positions",
        index_rows,
        Watch::Selection,
        &|s, j| {
            if j == 0 {
                s.set_query_offsets(0, 1024);
            }
        },
        &plain,
    );
    run(
        &mut session,
        "frozen history",
        probe,
        Watch::Output,
        &|s, j| {
            if j > 0 {
                s.mtp_truncate(0).expect("invariant: truncation");
            }
        },
        &plain,
    );
    let e_row = 8;
    run(
        &mut session,
        "wrong expert",
        e_row + 1,
        Watch::Output,
        &|s, j| {
            if j == e_row {
                let set = &cpu.routing[e_row];
                let outsider = (0..)
                    .find(|e| !set.contains(e))
                    .expect("invariant: free expert");
                let mut wrong: Vec<u32> = set.iter().map(|&e| e as u32).collect();
                wrong[0] = outsider as u32;
                s.mtp_forced_routing = Some(wrong);
            }
        },
        &plain,
    );
    run(
        &mut session,
        "wrong block",
        b_row + 1,
        Watch::Output,
        &|s, j| {
            if j == b_row {
                let blocks =
                    trace_blocks(trace, b_row, keep, compress).expect("invariant: sparse regime");
                let outsider = (0..)
                    .find(|b| !blocks.contains(b))
                    .expect("invariant: free block");
                let mut wrong: Vec<u32> = blocks.iter().map(|&b| b as u32).collect();
                wrong[0] = outsider as u32;
                wrong.sort_unstable();
                s.mtp_forced_selection = Some(wrong);
            }
        },
        &plain,
    );

    // Resume: point at `cp` rows, three stray drafts that complete a
    // block (`cp + 2` finishes block `(cp + 2) / 4`), restore, then exact
    // continuation up to `cp + 8`.
    session.reset().expect("invariant: reset");
    let cp = sparse_start - 2;
    assert_eq!((cp + 2) % compress, compress - 1, "the block must complete");
    for j in 0..cp {
        session
            .mtp_step(
                MtpInput::Host(&h[j * width..(j + 1) * width]),
                next[j],
                false,
                false,
            )
            .expect("invariant: history");
    }
    let checkpoint = session.checkpoint(None).expect("invariant: resume point");
    for j in cp..cp + 3 {
        let parasite = &h[(rows - 1 - j) * width..(rows - j) * width];
        session
            .mtp_step(MtpInput::Host(parasite), next[rows - 1 - j], false, false)
            .expect("invariant: draft parasite");
    }
    session
        .restore(&checkpoint)
        .expect("invariant: restauration");
    let mut resumed = 0.0_f64;
    for j in cp..cp + 8 {
        let step = session
            .mtp_step(
                MtpInput::Host(&h[j * width..(j + 1) * width]),
                next[j],
                false,
                true,
            )
            .expect("invariant: continuation");
        resumed = nan_max(
            resumed,
            golden_error(&step.hidden.expect("invariant: sortie"), cpu_row(j)),
        );
    }
    // Chained draft: resident input (output of the previous step) against the
    // same input read back on the host, bit for bit.
    // Real copy: the session output buffer is overwritten by the host
    // step, an alias would skew the comparison.
    let host_copy = read_f32_buffer(
        session
            .mtp_hidden_buffer()
            .expect("invariant: resident output"),
        width,
    )
    .expect("invariant: readback");
    let chained = metal::Device::system_default()
        .expect("invariant: device Metal")
        .new_buffer_with_data(
            host_copy.as_ptr().cast(),
            std::mem::size_of_val(host_copy.as_slice()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
    let before = session.checkpoint(None).expect("invariant: resume point");
    let token = next[cp + 8];
    let from_host = session
        .mtp_step(MtpInput::Host(&host_copy), token, false, true)
        .expect("invariant: host draft");
    session.restore(&before).expect("invariant: restauration");
    let from_buffer = session
        .mtp_step(MtpInput::Resident(&chained), token, false, true)
        .expect("invariant: resident draft");
    assert_eq!(from_host.argmax, from_buffer.argmax, "chained draft");
    let bits = |v: Option<Vec<f32>>| -> Vec<u32> {
        v.expect("invariant: sortie")
            .iter()
            .map(|x| x.to_bits())
            .collect()
    };
    assert_eq!(
        bits(from_host.hidden),
        bits(from_buffer.hidden),
        "resident input ≠ host input"
    );
    eprintln!("resume after stray drafts: output gap {resumed:.2e}");
    assert!(
        within(resumed, ANCHORED_OUTPUT_TOL),
        "continuation after resume: {resumed:.2e}"
    );
    assert!(green, "resident MTP N2 red");
}

/// Batched and replay verification against AR, bit for bit: after a context of
/// `P` tokens of the N2 golden (dense and `P` = 2046..2052 and 4099..4100,
/// around the sparse regime entry), `verify` at R = 1..8 must return for
/// each row the argmax and the hc residual before mixer of AR (same bits).
/// Then, for each `k` from 0 to R - 1: `accept(k)` followed by a step on a
/// divergent token must equal AR `t_0..t_k` then that token (argmax and residuals of
/// all layers): the rollback (DeltaNet, KV, raw keys, PLE)
/// is exact. A second verification, or a step, before `accept` is refused.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4EXP_GOLDEN"]
fn resident_verify_rows_and_accept_match_ar_bitwise() {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    #[cfg(feature = "devtools")]
    ops::install_profile();
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let Some(golden) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN") else {
        return;
    };
    assert!(
        !crate::KernelProfile::for_legacy_executor().qmv_u8_dot4,
        "dot4 disables batched verification"
    );
    let rows = super::session::VERIFY_ROWS;
    let contexts = [
        62, 63, 64, 65, 2046, 2047, 2048, 2049, 2050, 2051, 2052, 4099, 4100,
    ];
    // NOTE: Short N2 fixtures must still exercise the second sparse boundary.
    // These are forced inputs. AR computes the reference on the same device.
    let ids: Vec<_> = n2_input_ids(&golden)
        .into_iter()
        .cycle()
        .take(4100 + rows)
        .collect();
    assert_eq!(ids.len(), 4100 + rows);
    let capacity = contexts.iter().max().expect("invariant: nonempty contexts") + rows + 2;
    let open = || {
        FlashNextSession::open(
            Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"),
            capacity,
            Some(&crate::MemoryGuard::process()),
        )
        .expect("invariant: session")
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    // A single session (two copies of the weights would exceed the ceiling): the
    // AR references and the verifications restart from the same resume point.
    let mut session = open();
    let state = |session: &FlashNextSession| {
        (
            session.state_digest().expect("invariant: state"),
            session.raw_ring_bits().expect("invariant: full raw rings"),
        )
    };
    for context in contexts {
        let tokens = &ids[context..context + rows];
        let divergent = (0..=rows)
            .find(|token| !tokens.contains(token))
            .expect("invariant: eight tokens exclude at least one of nine ids");
        session.reset().expect("invariant: reset");
        for &token in &ids[..context] {
            session.replay(token).expect("invariant: replay");
        }
        let base = session.checkpoint(None).expect("invariant: resume point");
        // AR references: steps t_0..t_7 (residual before mixer = output of the
        // last layer), then for each k, t_0..t_k and the divergent token.
        let mut want = Vec::new();
        let mut logits = Vec::new();
        for &token in tokens {
            let step = session.step(token, true, true).expect("invariant: AR step");
            let projected = step.logits.expect("invariant: requested AR logits");
            assert!(projected.iter().all(|v| v.is_finite()));
            logits.push(bits(&projected));
            let layers = step.layers.expect("invariant: residuals");
            want.push((step.argmax, layers[layers.len() - 1].clone()));
        }
        let mut continuations = Vec::new();
        for k in 0..rows {
            session.restore(&base).expect("invariant: resume");
            for &token in &tokens[..=k] {
                session
                    .step(token, false, false)
                    .expect("invariant: AR step");
            }
            let digest = state(&session);
            let step = session
                .step(divergent, true, true)
                .expect("invariant: continuation AR");
            continuations.push((
                step.argmax,
                step.layers.expect("invariant: residuals"),
                digest,
                bits(
                    &step
                        .logits
                        .expect("invariant: requested continuation logits"),
                ),
            ));
        }
        for count in 1..=rows {
            for batched in [false, true] {
                session.verify_batched = Some(batched);
                for (k, (argmax, reference, digest, next_logits)) in
                    continuations[..count].iter().enumerate()
                {
                    session.restore(&base).expect("invariant: resume");
                    // A process default (or an outer scope) enabling dense Steel
                    // must not leak into verification, and must be restored afterwards.
                    let got = super::qsa_rows::with_qsa_dense_steel(true, || {
                        let got = crate::metal_backend::ops::shadow::capture(|| {
                            session.verify(&tokens[..count])
                        });
                        assert!(super::qsa_rows::qsa_dense_steel_enabled());
                        got
                    })
                    .expect("invariant: verification");
                    let actual: Vec<_> = got
                        .words
                        .iter()
                        .filter(|(name, _)| name.ends_with("head logits"))
                        .flat_map(|(_, words)| words.iter().copied())
                        .collect();
                    assert!(
                        actual.iter().eq(logits[..count].iter().flatten()),
                        "head logits batched={batched} R={count} P={context} k={k}"
                    );
                    got.assert_verification(batched, count);
                    let got = got.output;
                    assert_eq!(got.len(), count);
                    assert!(
                        session.verify(tokens).is_err(),
                        "second verification accepted"
                    );
                    assert!(
                        session.step(tokens[0], false, false).is_err(),
                        "step accepted while pending"
                    );
                    for (r, (row, (want_argmax, residual))) in got.iter().zip(&want).enumerate() {
                        assert_eq!(
                            row.argmax, *want_argmax,
                            "batched {batched}, R {count}, P {context}, row {r}: argmax"
                        );
                        assert_eq!(
                            bits(&row.residual),
                            bits(residual),
                            "batched {batched}, R {count}, P {context}, row {r}: residual"
                        );
                    }
                    assert!(session.accept(count).is_err(), "acceptance out of bounds");
                    session.accept(k).expect("invariant: acceptation");
                    assert_eq!(session.position(), context + k + 1);
                    // Direct state oracle: DeltaNet, KV prefixes and valid pooled blocks,
                    // the full raw ring, PLE ring, step and context.
                    assert!(
                        state(&session) == *digest,
                        "R {count}, P {context}, k {k}: accepted state (batched {batched})"
                    );
                    let after = session
                        .step(divergent, true, true)
                        .expect("invariant: continuation");
                    assert_eq!(
                        after.argmax, *argmax,
                        "batched {batched}, R {count}, P {context}, k {k} : argmax"
                    );
                    assert!(
                        bits(&after.logits.expect("invariant: continuation logits"))
                            == *next_logits,
                        "continuation logits batched={batched} R={count} P={context} k={k}"
                    );
                    let layers = after.layers.expect("invariant: residuals");
                    assert_eq!(layers.len(), reference.len());
                    for (layer, (x, y)) in layers.iter().zip(reference).enumerate() {
                        assert_eq!(
                            bits(x),
                            bits(y),
                            "batched {batched}, R {count}, P {context}, k {k}, layer {layer}"
                        );
                    }
                }
            }
        }
        session.verify_batched = Some(true);
        eprintln!("verification P {context}: R = 1..8, every k, both paths identical to AR");
        if context != 2047 {
            continue;
        }
        // Mutations (k = 1, P = 2047): each must move the state or the
        // outputs away from AR.
        use super::session::VerifyMutation;
        for mutation in [
            VerifyMutation::CaptureNext,
            VerifyMutation::NoTruncate,
            VerifyMutation::StaleContext,
            VerifyMutation::PleStepOff,
            VerifyMutation::AliasFirstRow,
            VerifyMutation::WrongResidual,
        ] {
            session.restore(&base).expect("invariant: resume");
            session.verify_mutation = Some(mutation);
            let got = session
                .verify(tokens)
                .expect("invariant: mutated verification");
            session.accept(1).expect("invariant: mutated acceptance");
            session.verify_mutation = None;
            let rows_differ = got.iter().zip(&want).any(|(row, (argmax, residual))| {
                row.argmax != *argmax || bits(&row.residual) != bits(residual)
            });
            let state_differs = state(&session) != continuations[1].2;
            eprintln!("mutation {mutation:?}: outputs ≠ {rows_differ}, state ≠ {state_differs}");
            assert!(
                rows_differ || state_differs,
                "mutation {mutation:?} not detected"
            );
        }
        // Encoding failure injected on the last row: nothing is committed.
        session.restore(&base).expect("invariant: resume");
        let before = state(&session);
        session.fail_verify_row = Some(rows - 1);
        assert!(session.verify(tokens).is_err(), "injected failure ignored");
        session.fail_verify_row = None;
        assert!(
            state(&session) == before,
            "state modified by an unsubmitted verification"
        );
        // Refusals: no acceptance without verification; during a transaction,
        // no replay, no MTP step, no resume point, no resume.
        assert!(
            session.accept(0).is_err(),
            "acceptance without verification"
        );
        assert!(
            session.accept(usize::MAX).is_err(),
            "acceptance out of bounds"
        );
        assert!(session.verify(&[]).is_err(), "empty verification");
        assert!(
            session.verify(&[usize::MAX]).is_err(),
            "token out of vocabulary"
        );
        assert!(session.verify(&ids[..rows + 1]).is_err(), "too many rows");
        session.verify(&tokens[..2]).expect("invariant: two rows");
        assert!(session.replay(tokens[0]).is_err(), "replay while pending");
        assert!(
            session.checkpoint(None).is_err(),
            "resume point while pending"
        );
        assert!(session.restore(&base).is_err(), "resume while pending");
        if session.mtp_rows().is_some() {
            assert!(
                session
                    .mtp_step(
                        super::session::MtpInput::Host(&want[0].1),
                        tokens[0],
                        false,
                        false
                    )
                    .is_err(),
                "MTP step while pending"
            );
        }
        session.accept(0).expect("invariant: acceptance of one row");
        assert!(
            state(&session) == continuations[0].2,
            "two rows, k = 0: state ≠ AR"
        );
        // A single row: no capture or restore.
        session.restore(&base).expect("invariant: resume");
        let one = session.verify(&tokens[..1]).expect("invariant: one row");
        assert_eq!(one[0].argmax, want[0].0, "one row: argmax");
        assert_eq!(
            bits(&one[0].residual),
            bits(&want[0].1),
            "one row: residual"
        );
        session.accept(0).expect("invariant: acceptation");
        assert!(state(&session) == continuations[0].2, "one row: state ≠ AR");
        // `reset` during a transaction lifts it and makes the session usable again.
        session.verify(tokens).expect("invariant: verification");
        session.reset().expect("invariant: pending reset");
        session
            .step(ids[0], false, false)
            .expect("invariant: step after reset");
    }
}

/// Distinct staged inputs must survive batching, including a pooled-key
/// boundary, and the residual must still seed a resident MTP continuation.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR"]
fn mtp_rebuild_matches_full_steps_bitwise() {
    check_mtp_rebuild_matches_full_steps_bitwise(false);
}

/// A reduced budget exercises sparse rebuild rows and two resident
/// continuations without replaying thousands of prefix pairs.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR"]
fn mtp_rebuild_matches_full_steps_bitwise_sparse() {
    check_mtp_rebuild_matches_full_steps_bitwise(true);
}

fn check_mtp_rebuild_matches_full_steps_bitwise(sparse: bool) {
    use super::session::MtpInput;
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let open = || {
        let mut checkpoint = Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint");
        if sparse {
            // Keep one complete block: the second complete block enters QSA
            // sparse selection, and the third is pooled by the continuation.
            checkpoint.config.indexer_budget = checkpoint.config.indexer_compress;
        }
        let rows = if sparse {
            3 * checkpoint.config.indexer_compress - 1
        } else {
            7
        };
        let session =
            FlashNextSession::open(checkpoint, rows + 2, Some(&crate::MemoryGuard::process()))
                .expect("invariant: session");
        (session, rows)
    };
    let (mut session, rows) = open();
    let width = session.hc_width();
    let residuals: Vec<Vec<f32>> = (0..rows)
        .map(|row| {
            (0..width)
                .map(|col| ((col % 19) as f32 - 9.0) * (row + 1) as f32 / 32.0)
                .collect()
        })
        .collect();
    let pairs: Vec<_> = residuals
        .iter()
        .enumerate()
        .map(|(i, h)| (h.as_slice(), i + 1))
        .collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let seed = |session: &mut FlashNextSession| {
        session.reset().expect("invariant: reset");
        for &(h, token) in &pairs[..2] {
            session
                .mtp_step(MtpInput::Host(h), token, false, false)
                .expect("invariant: prefix");
        }
        session.mtp_snapshot_raw().expect("invariant: snapshot");
    };
    seed(&mut session);
    let prefix = session.mtp_state_digest().expect("invariant: prefix state");
    let mut sparse_rebuild_rows = 0;
    for &(h, token) in &pairs[2..] {
        let step = session
            .mtp_step(MtpInput::Host(h), token, false, false)
            .expect("invariant: full MTP step");
        sparse_rebuild_rows += usize::from(step.qsa.is_some());
    }
    assert_eq!(sparse_rebuild_rows > 0, sparse, "rebuild regime");
    let expected_state = session.mtp_state_digest().expect("invariant: full state");
    let previous = session
        .mtp_hidden_buffer()
        .cloned()
        .expect("invariant: MTP residual");
    let expected_hidden = bits(&read_f32_buffer(&previous, width).expect("invariant: hidden"));
    drop(previous);
    let expected_next: Vec<_> = (rows + 1..=rows + 2)
        .map(|token| {
            let previous = session
                .mtp_hidden_buffer()
                .cloned()
                .expect("invariant: MTP residual");
            let next = session
                .mtp_step(MtpInput::Resident(&previous), token, true, true)
                .expect("invariant: full continuation");
            assert_eq!(next.qsa.is_some(), sparse, "continuation regime");
            let state = session
                .mtp_state_digest()
                .expect("invariant: continuation state");
            (next, state)
        })
        .collect();

    // reset() only truncates lengths: reusing the reference's KV and pooled
    // keys could hide missing rebuild writes. Allocate an independent session.
    drop(session);
    let (mut session, _) = open();
    seed(&mut session);
    assert_eq!(
        session.mtp_state_digest().expect("invariant: fresh prefix"),
        prefix
    );
    session
        .mtp_rebuild(&pairs[2..], None)
        .expect("invariant: batched rebuild");
    assert_eq!(session.mtp_rows(), Some(pairs.len()));
    assert_eq!(
        session
            .mtp_state_digest()
            .expect("invariant: rebuilt state"),
        expected_state
    );
    let previous = session
        .mtp_hidden_buffer()
        .cloned()
        .expect("invariant: rebuilt residual");
    assert_eq!(
        bits(&read_f32_buffer(&previous, width).expect("invariant: hidden")),
        expected_hidden
    );
    drop(previous);
    for (token, (expected_next, expected_state)) in (rows + 1..=rows + 2).zip(&expected_next) {
        let previous = session
            .mtp_hidden_buffer()
            .cloned()
            .expect("invariant: rebuilt residual");
        let next = session
            .mtp_step(MtpInput::Resident(&previous), token, true, true)
            .expect("invariant: rebuilt continuation");
        assert_eq!(next.argmax, expected_next.argmax);
        assert_eq!(
            bits(next.logits.as_deref().expect("invariant: logits")),
            bits(expected_next.logits.as_deref().expect("invariant: logits"))
        );
        assert_eq!(
            bits(next.hidden.as_deref().expect("invariant: hidden")),
            bits(expected_next.hidden.as_deref().expect("invariant: hidden"))
        );
        assert_eq!(next.qsa.is_some(), sparse, "continuation regime");
        if let (Some((blocks, scores)), Some((want_blocks, want_scores))) =
            (&next.qsa, &expected_next.qsa)
        {
            assert_eq!(blocks, want_blocks, "sparse selection");
            assert_eq!(bits(scores), bits(want_scores), "sparse scores");
        }
        assert_eq!(
            &session
                .mtp_state_digest()
                .expect("invariant: continuation state"),
            expected_state
        );
    }
    session.mtp_truncate(2).expect("invariant: raw restore");
    assert_eq!(
        session
            .mtp_state_digest()
            .expect("invariant: restored state"),
        prefix
    );
    // Nothing was submitted on an encoding failure, even after earlier
    // pairs crossed a pooled-key boundary while advancing host lengths.
    for fail_at in [0, 2, 4] {
        let error = session
            .mtp_rebuild(&pairs[2..], Some(fail_at))
            .expect_err("invariant: injected rebuild failure");
        assert!(error.to_string().contains("injected"), "{error}");
        assert_eq!(session.mtp_rows(), Some(2));
        assert_eq!(
            session.mtp_state_digest().expect("invariant: failed state"),
            prefix
        );
        session
            .mtp_snapshot_raw()
            .expect("invariant: encoding failure remains recoverable");
    }
}

/// D1 stays greedy-exact; forced acceptance guarantees that rebuild and its
/// failure paths are exercised even when this prompt's natural drafts miss.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4EXP_GOLDEN"]
fn speculative_d1_rebuild_matches_ar_and_reports_failures() {
    use super::session::MtpInput;
    use super::speculative::{generate_ar, generate_speculative, SpecOptions};
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let Some(golden) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN") else {
        return;
    };
    let ids = n2_input_ids(std::path::Path::new(&golden));
    let prompt = &ids[..32];
    let open = || {
        FlashNextSession::open(
            Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"),
            64,
            Some(&crate::MemoryGuard::process()),
        )
        .expect("invariant: session")
    };
    let mut session = open();
    let reference = generate_ar(&mut session, prompt, 16, &[]).expect("invariant: AR");
    let reference_state = session.state_digest().expect("invariant: AR state");
    let oracle =
        |_: usize, emitted: usize, rank: usize, _: usize| reference.tokens[emitted + 1 + rank];
    let forced = SpecOptions {
        overrides: Some(&oracle),
        ..SpecOptions::default()
    };
    for options in [&SpecOptions::default(), &forced] {
        let spec = generate_speculative(&mut session, prompt, 16, 1, &[], options)
            .expect("invariant: greedy D1");
        assert_eq!(spec.tokens, reference.tokens);
        assert_eq!(spec.residuals.len(), reference.residuals.len());
        for (got, want) in spec.residuals.iter().zip(&reference.residuals) {
            assert!(got
                .iter()
                .map(|x| x.to_bits())
                .eq(want.iter().map(|x| x.to_bits())));
        }
        assert!(session.state_digest().expect("invariant: D1 state") == reference_state);
        if options.overrides.is_some() {
            assert!(spec.accepted.contains(&1), "rebuild was not exercised");
        }
    }
    let failing = SpecOptions {
        overrides: Some(&oracle),
        fail_rebuild: Some((1, 0)),
        ..SpecOptions::default()
    };
    let error = generate_speculative(&mut session, prompt, 16, 1, &[], &failing)
        .err()
        .expect("invariant: injected encoding failure");
    assert!(error.to_string().contains("injected"), "{error}");
    assert_eq!(session.mtp_rows(), Some(prompt.len() + 2));
    assert_eq!(session.position(), prompt.len() + 4);
    session
        .mtp_snapshot_raw()
        .expect("invariant: encoding failure remains recoverable");

    // Three output tokens run exactly one full-acceptance D1 cycle, then
    // emit the pending token. Capture its completed rebuild, including the
    // new KV row and raw key, before injecting a post-submission failure.
    let first_cycle = generate_speculative(&mut session, prompt, 3, 1, &[], &forced)
        .expect("invariant: completed first cycle");
    assert_eq!(first_cycle.accepted, [1]);
    assert_eq!(first_cycle.tokens, reference.tokens[..3]);
    assert_eq!(session.mtp_rows(), Some(prompt.len() + 1));
    let completed_state = session
        .mtp_state_digest()
        .expect("invariant: completed rebuild state");

    // An independent session cannot inherit the reference's completed rows.
    // The hook fails only after commit_and_wait: the rebuild has executed,
    // and poisoning prevents the cycle's cleanup from truncating its rows.
    drop(session);
    let mut session = open();
    session.fail_mtp_rebuild_completion = true;
    let error = generate_speculative(&mut session, prompt, 16, 1, &[], &forced)
        .err()
        .expect("invariant: injected completion failure");
    assert!(
        error.to_string().contains("completion failed (injected)"),
        "{error}"
    );
    assert!(
        !session.fail_mtp_rebuild_completion,
        "completion hook not reached"
    );
    assert_eq!(session.mtp_rows(), Some(prompt.len() + 1));
    assert_eq!(session.position(), prompt.len() + 2);
    assert_eq!(
        session
            .mtp_state_digest()
            .expect("invariant: executed rebuild state"),
        completed_state,
        "completion failure must occur after the rebuild writes"
    );
    assert!(session.mtp_truncate(prompt.len()).is_err());
    assert_eq!(session.mtp_rows(), Some(prompt.len() + 1));
    assert!(session.mtp_snapshot_raw().is_err());
    assert!(session.mtp_rebuild(&[], None).is_err());
    assert!(session.verify(&[prompt[0]]).is_err());
    assert!(session
        .mtp_step(
            MtpInput::Host(&reference.residuals[0]),
            prompt[0],
            false,
            false
        )
        .is_err());
    session.reset().expect("invariant: recovery reset");
    session
        .mtp_rebuild(&[(&reference.residuals[0], prompt[0])], None)
        .expect("invariant: rebuild after reset");
}

/// Strict identity of MTP speculative decoding (single-row steps) against greedy AR:
/// 8 real prompts (N2 golden of 64, 512, 2040 and 3000 tokens, frozen wikitext of
/// 1024 and 2600 tokens, two tokenized code files) × 256 tokens, at
/// depths 1, 2 and 3: same tokens, and same residuals before mixer bit for bit
/// on the common committed positions. The 2040-token prompt crosses
/// 2047-2052 during generation. Edge cases: forced wrong drafts (total
/// rejection), stop token met along the way, capacity reached at the end
/// of generation. Acceptance (tokens per cycle) is published.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4EXP_GOLDEN, SARAGOSSA_FLASH_NEXT_CORPUS"]
fn speculative_greedy_matches_ar_bitwise() {
    // generate_ar always replays. Only the draft sensitivity probes below
    // switch to FAST, with their own matched prompt and sequential oracle.
    crate::runtime_flags::with_qwen4_prefill_fast(false, check_speculative_replay);
}

fn check_speculative_replay() {
    use super::session::MtpInput;
    use super::speculative::{
        generate_ar, generate_speculative, Generation, SpecMutation, SpecOptions,
    };
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let none = SpecOptions::default();
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let Some(golden) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN") else {
        return;
    };
    let corpus = std::path::PathBuf::from(
        std::env::var_os("SARAGOSSA_FLASH_NEXT_CORPUS")
            .expect("invariant: SARAGOSSA_FLASH_NEXT_CORPUS required"),
    );
    let ids = n2_input_ids(std::path::Path::new(&golden));
    let wiki: Vec<usize> = std::fs::read(corpus.join("ids.u32"))
        .expect("invariant: corpus")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    let tokenizer =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).expect("invariant: tokenizer");
    let code = |name: &str, len: usize| -> Vec<usize> {
        let text = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/rowsexact")
                .join(name),
        )
        .expect("invariant: code fixture");
        let ids: Vec<usize> = tokenizer
            .encode(text, false)
            .expect("invariant: tokenization")
            .get_ids()
            .iter()
            .map(|&t| t as usize)
            .collect();
        ids[..len.min(ids.len())].to_vec()
    };
    let prompts: Vec<(&str, Vec<usize>)> = vec![
        ("golden 64", ids[..64].to_vec()),
        ("golden 512", ids[..512].to_vec()),
        ("golden 2040", ids[..2040].to_vec()),
        ("golden 3000", ids[..3000].to_vec()),
        ("wikitext 1024", wiki[..1024].to_vec()),
        ("wikitext 2600", wiki[4096..4096 + 2600].to_vec()),
        ("code4k-1", code("code4k-1.txt", 1024)),
        ("code4k-2", code("code4k-2.txt", 1500)),
    ];
    let generated = 256;
    let capacity = 3000 + generated + 4;
    let mut session = FlashNextSession::open(
        Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"),
        capacity,
        Some(&crate::MemoryGuard::process()),
    )
    .expect("invariant: session");
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let same = |label: &str, ar: &Generation, spec: &Generation| {
        assert_eq!(spec.tokens, ar.tokens, "{label}: tokens");
        // `residuals[i]`: residual of the position that produces `tokens[i]`.
        assert_eq!(
            spec.residuals.len(),
            ar.residuals.len(),
            "{label}: residuals"
        );
        for (i, (a, b)) in ar.residuals.iter().zip(&spec.residuals).enumerate() {
            assert_eq!(bits(a), bits(b), "{label}: residual {i}");
        }
    };
    // Tokens, residuals and final trunk state (position, KV, DeltaNet, PLE)
    // equal to AR: the last emitted token is consumed by neither one nor the
    // other.
    let check = |session: &mut FlashNextSession,
                 label: &str,
                 prompt: &[usize],
                 budget: usize,
                 depth: usize,
                 stop: &[usize],
                 options: &SpecOptions<'_>|
     -> Generation {
        let ar = generate_ar(session, prompt, budget, stop).expect("invariant: AR");
        let ar_state = session.state_digest().expect("invariant: AR state");
        let spec = generate_speculative(session, prompt, budget, depth, stop, options)
            .expect("invariant: speculative");
        same(label, &ar, &spec);
        assert!(
            session.state_digest().expect("invariant: state") == ar_state,
            "{label}: final trunk state"
        );
        spec
    };
    let started = std::time::Instant::now();
    for (label, prompt) in &prompts {
        let ar = generate_ar(&mut session, prompt, generated, &[]).expect("invariant: AR");
        let ar_state = session.state_digest().expect("invariant: AR state");
        for depth in 1..=3 {
            let spec = generate_speculative(&mut session, prompt, generated, depth, &[], &none)
                .expect("invariant: speculative");
            same(&format!("{label}, depth {depth}"), &ar, &spec);
            assert!(
                session.state_digest().expect("invariant: state") == ar_state,
                "{label}, depth {depth}: final trunk state"
            );
            let cycles = spec.accepted.len().max(1);
            let per_cycle =
                spec.accepted.iter().map(|k| k + 1).sum::<usize>() as f64 / cycles as f64;
            eprintln!(
                "{label}, depth {depth}: identical; {per_cycle:.2} tokens per cycle over {cycles} cycles"
            );
        }
    }
    // Total rejection: each draft forced wrong.
    let (_, prompt) = &prompts[1];
    let wrong = |_: usize, _: usize, _: usize, draft: usize| (draft + 1) % 1000;
    let forced = SpecOptions {
        overrides: Some(&wrong),
        ..SpecOptions::default()
    };
    let spec = check(&mut session, "total rejection", prompt, 64, 3, &[], &forced);
    // A forced draft may land on the target by chance: published count.
    eprintln!(
        "forced rejection: {} drafts accepted over {} cycles",
        spec.accepted.iter().sum::<usize>(),
        spec.accepted.len()
    );
    // Stop: stop token taken in the middle of the AR generation.
    let full = generate_ar(&mut session, prompt, 96, &[]).expect("invariant: AR");
    let stop = [full.tokens[40]];
    let spec = check(&mut session, "stop", prompt, 96, 3, &stop, &none);
    assert!(stop.contains(spec.tokens.last().expect("invariant: tokens")));
    // Forced full acceptance (drafts = AR tokens): each cycle
    // ends on an accepted draft, including at the end of the budget.
    let reference = generate_ar(&mut session, prompt, 64, &[]).expect("invariant: AR");
    let oracle = |_: usize, emitted: usize, rank: usize, _: usize| {
        *reference
            .tokens
            .get(emitted + 1 + rank)
            .expect("invariant: oracle draft in the AR output")
    };
    let all = SpecOptions {
        overrides: Some(&oracle),
        ..SpecOptions::default()
    };
    for budget in 2..=8 {
        let spec = check(
            &mut session,
            &format!("full acceptance, budget {budget}"),
            prompt,
            budget,
            3,
            &[],
            &all,
        );
        // Expected cycles: 3 drafts accepted as long as the budget allows,
        // the last cycle reduced to `remaining − 2`, the last token emitted alone.
        let mut expected = Vec::new();
        let mut left = budget;
        while left >= 2 {
            let k = (left - 2).min(3);
            expected.push(k);
            left -= k + 1;
        }
        assert_eq!(spec.accepted, expected, "budget {budget} : acceptations");
    }
    // Capacity: generation up to the second-to-last then the last position.
    let (_, prompt) = &prompts[3];
    for budget in [capacity - prompt.len(), capacity - prompt.len() + 1] {
        check(
            &mut session,
            &format!("capacity, budget {budget}"),
            prompt,
            budget,
            3,
            &[],
            &none,
        );
        assert_eq!(
            session.mtp_rows(),
            Some(session.position() - 1),
            "MTP history at the end of generation"
        );
    }

    // Replay the verified pairs (h_j, x_{j+1}) one at a time. FAST seeds
    // through the penultimate prompt row, leaving the same last token for
    // the first AR step as generate_speculative. Index D_1 by emitted tokens.
    let reference_drafts = |session: &mut FlashNextSession, prompt: &[usize], tokens: &[usize]| {
        session.reset().expect("invariant: reset");
        let start = prompt.len() - 1;
        let prefix = if crate::runtime_flags::qwen4_prefill_fast() {
            session.prefill_mtp(prompt).expect("invariant: FAST seed");
            assert_eq!(session.mtp_rows(), Some(start));
            &prompt[start..]
        } else {
            prompt
        };
        let mut drafts = Vec::with_capacity(tokens.len());
        let mut current = prefix[0];
        for &next in prefix[1..].iter().chain(tokens) {
            let row = session
                .verify(&[current])
                .expect("invariant: reference step");
            session.accept(0).expect("invariant: acceptation");
            let step = session
                .mtp_step(MtpInput::Host(&row[0].residual), next, false, false)
                .expect("invariant: reference MTP step");
            if session.position() >= prompt.len() {
                assert_eq!(row[0].argmax as usize, next, "sequential AR token");
                drafts.push(step.argmax as usize);
            }
            current = next;
        }
        assert_eq!(drafts.len(), tokens.len());
        drafts
    };
    let first_drafts = |session: &mut FlashNextSession,
                        prompt: &[usize],
                        mutation: Option<SpecMutation>|
     -> (Generation, Vec<Option<usize>>) {
        // D_1 per cycle: an end-of-budget cycle may have no draft.
        let seen = std::cell::RefCell::new(Vec::new());
        let record = |cycle: usize, _: usize, rank: usize, draft: usize| {
            if rank == 0 {
                let mut seen = seen.borrow_mut();
                if seen.len() <= cycle {
                    seen.resize(cycle + 1, None);
                }
                seen[cycle] = Some(draft);
            }
            draft
        };
        let options = SpecOptions {
            overrides: Some(&record),
            mutation,
            ..SpecOptions::default()
        };
        // A replay leaves this test counter untouched, including across reset.
        session.guarded_chunk_rows = 0;
        let out = generate_speculative(session, prompt, generated, 3, &[], &options)
            .expect("invariant: speculative");
        (out, seen.into_inner())
    };
    let draft_gaps = |out: &Generation, drafts: &[Option<usize>], reference: &[usize]| {
        let mut emitted = 0;
        let mut gaps = 0;
        for (c, cycle) in out.cycles.iter().enumerate() {
            let draft = drafts.get(c).copied().flatten();
            assert_eq!(draft.is_some(), cycle.depth > 0, "D_1 at cycle {c}");
            gaps += usize::from(draft.is_some_and(|d| d != reference[emitted]));
            emitted += 1 + cycle.accepted;
        }
        assert_eq!(emitted + 1, reference.len(), "last token stays pending");
        gaps
    };
    // Replay can keep the same winning draft despite the extra KV rows
    // (golden 512). Require actual argmax changes on the FAST trajectory,
    // and independently check the exact number of leaked rows on replay.
    // NOTE: A mutation may leave every argmax intact on one prompt (code4k-1
    // keeps all drafts under NoTruncate), so detection is required per
    // mutation across the two prompts, not per prompt.
    let mut detected = [0usize; 2];
    for index in [1, 6] {
        let (label, prompt) = &prompts[index];
        for fast in [false, true] {
            crate::runtime_flags::with_qwen4_prefill_fast(fast, || {
                let (spec, drafts) = first_drafts(&mut session, prompt, None);
                let rows = session.guarded_chunk_rows;
                assert_eq!(rows > 1, fast, "{label}: expected FAST={fast}");
                let reference = reference_drafts(&mut session, prompt, &spec.tokens);
                assert_eq!(session.guarded_chunk_rows, rows, "{label}: reference chunk");
                let gaps = draft_gaps(&spec, &drafts, &reference);
                eprintln!(
                    "{label}, FAST={fast}: {} cycles, {gaps} D_1 gaps",
                    spec.cycles.len()
                );
                assert_eq!(gaps, 0, "{label}, FAST={fast}: drafts ≠ AR history");
                if !fast {
                    return;
                }
                for (m, mutation) in [SpecMutation::NoTruncate, SpecMutation::StaleHistory]
                    .into_iter()
                    .enumerate()
                {
                    let (mutated, drafts) = first_drafts(&mut session, prompt, Some(mutation));
                    assert_eq!(session.guarded_chunk_rows, rows, "{label}: mutation chunk");
                    assert_eq!(
                        mutated.tokens, spec.tokens,
                        "{label}: tokens under {mutation:?}"
                    );
                    let mismatches = draft_gaps(&mutated, &drafts, &reference);
                    eprintln!("{label}, FAST=true, mutation {mutation:?}: {mismatches} D_1 gaps");
                    detected[m] += mismatches;
                }
            });
        }
    }
    assert!(
        detected[0] > 0,
        "mutation NoTruncate not detected on any prompt"
    );
    assert!(
        detected[1] > 0,
        "mutation StaleHistory not detected on any prompt"
    );

    // State oracle of the MTP history (KV, pooled and raw keys) against the
    // sequential replay of the AR pairs, in dense (512) and sparse (3000) regimes.
    // The chained drafts write the raw key ring: without
    // restoration, a block is pooled with the key of a removed row.
    let mtp_state =
        |session: &mut FlashNextSession| session.mtp_state_digest().expect("invariant: MTP state");
    // Sparse prompt: 64 tokens, so that the NoTruncate mutation (draft rows
    // never removed) fits in the session capacity.
    for (index, budget) in [(1, generated), (3, 64)] {
        let (label, prompt) = &prompts[index];
        let spec = generate_speculative(&mut session, prompt, budget, 3, &[], &none)
            .expect("invariant: speculative");
        let state = mtp_state(&mut session);
        // The last emitted token is not consumed: the history stops at
        // the pair of the second-to-last.
        reference_drafts(&mut session, prompt, &spec.tokens[..budget - 1]);
        let reference = mtp_state(&mut session);
        assert!(state == reference, "{label}: MTP state ≠ sequential replay");
        for mutation in [
            SpecMutation::NoRawRestore,
            SpecMutation::NoTruncate,
            SpecMutation::StaleHistory,
        ] {
            let options = SpecOptions {
                mutation: Some(mutation),
                ..SpecOptions::default()
            };
            let mutated = generate_speculative(&mut session, prompt, budget, 3, &[], &options)
                .expect("invariant: mutated speculative");
            assert_eq!(
                mutated.tokens, spec.tokens,
                "{label}: tokens under {mutation:?}"
            );
            if mutation == SpecMutation::NoTruncate {
                // The anchor pair is verified even on a draftless cycle.
                // Each chained draft leaves one extra row before the rebuild.
                let extra: usize = mutated
                    .cycles
                    .iter()
                    .map(|c| c.depth.saturating_sub(1))
                    .sum();
                assert!(extra > 0, "{label}: no chained drafts");
                assert_eq!(session.mtp_rows(), Some(session.position() - 1 + extra));
                eprintln!("{label}, replay NoTruncate: {extra} extra MTP rows");
            }
            assert!(
                mtp_state(&mut session) != reference,
                "{label}: mutation {mutation:?} not detected by the MTP state"
            );
        }
        eprintln!("{label}: MTP state equal to the sequential replay, 3 mutations detected");
    }

    // Verification encoding failure at the 3rd cycle, after the drafts:
    // the MTP history goes back to its verified rows.
    let (_, prompt) = &prompts[1];
    let failing = SpecOptions {
        fail_verify_cycle: Some(3),
        ..SpecOptions::default()
    };
    assert!(generate_speculative(&mut session, prompt, 64, 3, &[], &failing).is_err());
    assert_eq!(
        session.mtp_rows(),
        Some(session.position()),
        "MTP history after a verification failure"
    );
    // Encoding failure of the history rebuild after two full-acceptance
    // cycles: at cycle 2, the clean history has `|prompt| + 8` rows and the
    // trunk is at `|prompt| + 12`. Fail before encoding the 2nd pair on an
    // aligned prefix (512), then the 3rd on a prefix congruent to 3 modulo 4
    // (515). Earlier pairs advanced host lengths, but the batch is never
    // submitted: no rebuild KV, pooled-key or raw-ring write has executed.
    // The history must retain the clean prefix restored after drafting.
    // Post-submission failure and poisoning are covered by the D1 test above.
    for (length, pair) in [(512, 1), (515, 2)] {
        let prompt = &ids[..length];
        let reference = generate_ar(&mut session, prompt, 64, &[]).expect("invariant: AR");
        let oracle = |_: usize, emitted: usize, rank: usize, _: usize| {
            *reference
                .tokens
                .get(emitted + 1 + rank)
                .expect("invariant: oracle draft in the AR output")
        };
        let failing = SpecOptions {
            overrides: Some(&oracle),
            fail_rebuild: Some((2, pair)),
            ..SpecOptions::default()
        };
        let error = generate_speculative(&mut session, prompt, 64, 3, &[], &failing)
            .err()
            .expect("invariant: injected failure");
        assert!(
            error.to_string().contains("injected"),
            "{length}: unexpected error {error}"
        );
        assert_eq!(session.mtp_rows(), Some(length + 8), "{length}: MTP rows");
        assert_eq!(session.position(), length + 12, "{length}: trunk position");
        let state = mtp_state(&mut session);
        // The prompt seeds length - 1 pairs. Replay through the cycle 2 anchor.
        reference_drafts(&mut session, prompt, &reference.tokens[..=8]);
        assert!(
            mtp_state(&mut session) == state,
            "{length}: MTP history after a rebuild failure"
        );
    }
    let (_, prompt) = &prompts[1];

    // Accepted stop draft: stop token = an accepted D_1 of which this is the
    // first occurrence in the output.
    let (spec, drafts) = first_drafts(&mut session, prompt, None);
    let mut emitted = 0;
    let mut accepted_stop = None;
    for (c, &k) in spec.accepted.iter().enumerate() {
        let index = emitted + 1;
        let draft = drafts.get(c).copied().flatten();
        if let Some(draft) =
            draft.filter(|&d| k >= 1 && spec.tokens.iter().position(|&t| t == d) == Some(index))
        {
            accepted_stop = Some(draft);
            break;
        }
        emitted += 1 + k;
    }
    let stop = [accepted_stop.expect("invariant: an accepted draft at first occurrence")];
    check(
        &mut session,
        "accepted stop draft",
        prompt,
        generated,
        3,
        &stop,
        &none,
    );
    // Rejected stop draft: a never-emitted token, forced as a draft.
    let full = generate_ar(&mut session, prompt, 64, &[]).expect("invariant: AR");
    let never = (0..)
        .find(|t| !full.tokens.contains(t))
        .expect("invariant: free token");
    let stop = [never];
    let reject = |cycle: usize, _: usize, rank: usize, draft: usize| {
        if cycle == 2 && rank == 0 {
            never
        } else {
            draft
        }
    };
    let options = SpecOptions {
        overrides: Some(&reject),
        ..SpecOptions::default()
    };
    let spec = check(
        &mut session,
        "rejected stop draft",
        prompt,
        64,
        3,
        &stop,
        &options,
    );
    same("rejected stop draft (without stop)", &full, &spec);
    // Zero depth (pure AR) and budgets from 0 to 3 tokens.
    for (depth, budget) in [(0, 32), (3, 0), (3, 1), (3, 2), (3, 3)] {
        check(
            &mut session,
            &format!("depth {depth}, budget {budget}"),
            prompt,
            budget,
            depth,
            &[],
            &none,
        );
    }
    assert!(generate_speculative(&mut session, prompt, 8, usize::MAX, &[], &none).is_err());
    eprintln!(
        "speculative identity: all green in {:.0} s",
        started.elapsed().as_secs_f64()
    );
}

/// Step 6 D, measurement (2): acceptance of a draft restricted to a
/// sub-vocabulary, on C at depth 3. The sub-vocabulary (the 32,000
/// most frequent tokens, or all seen tokens, plus EOS) is chosen on a
/// corpus distinct from the evaluation prompts: wikitext `corpus32k`,
/// `code4k-2`, `code4k-3`, `chat-1` to `chat-6`. Evaluation: golden 512
/// (prose) and `code4k-1` (code, 1024 tokens), 256 tokens, full drafts then
/// restricted; identity to AR verified. Published without a gate.
#[test]
#[ignore = "measurement: real weights, idle machine"]
fn measure_subvocab_draft_acceptance() {
    use super::speculative::{generate_ar, generate_speculative, Generation, SpecOptions};
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let Some(golden) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN") else {
        return;
    };
    let corpus = std::path::PathBuf::from(
        std::env::var_os("SARAGOSSA_FLASH_NEXT_CORPUS")
            .expect("invariant: SARAGOSSA_FLASH_NEXT_CORPUS required"),
    );
    let tokenizer =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).expect("invariant: tokenizer");
    let fixture = |name: &str| -> Vec<usize> {
        let text = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/rowsexact")
                .join(name),
        )
        .expect("invariant: fixture");
        tokenizer
            .encode(text, false)
            .expect("invariant: tokenization")
            .get_ids()
            .iter()
            .map(|&t| t as usize)
            .collect()
    };
    let ckpt = Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint");
    let (vocab, eos) = (ckpt.config.vocab, ckpt.config.eos as usize);
    // Frequencies on the corpus distinct from the evaluation prompts.
    let mut counts = vec![0usize; vocab];
    let mut seen_tokens = 0usize;
    let wiki: Vec<usize> = std::fs::read(corpus.join("ids.u32"))
        .expect("invariant: corpus")
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    let mut sources = vec![wiki];
    for name in ["code4k-2.txt", "code4k-3.txt"]
        .into_iter()
        .map(String::from)
        .chain((1..=6).map(|i| format!("chat-{i}.txt")))
    {
        sources.push(fixture(&name));
    }
    for &token in sources.iter().flatten() {
        if let Some(count) = counts.get_mut(token) {
            *count += 1;
            seen_tokens += 1;
        }
    }
    let mut ranked: Vec<usize> = (0..vocab).filter(|&t| counts[t] > 0).collect();
    ranked.sort_by(|a, b| counts[*b].cmp(&counts[*a]).then(a.cmp(b)));
    ranked.truncate(32_000);
    let mut mask = vec![false; vocab];
    for &token in &ranked {
        mask[token] = true;
    }
    mask[eos] = true;
    let size = mask.iter().filter(|&&keep| keep).count();
    eprintln!("sub-vocabulary: {size} tokens ({seen_tokens} corpus tokens)");

    let ids = n2_input_ids(std::path::Path::new(&golden));
    let code = fixture("code4k-1.txt");
    let prompts = [
        ("prose (golden 512)", ids[..512].to_vec()),
        ("code (code4k-1)", code[..1024.min(code.len())].to_vec()),
    ];
    let generated = 256;
    let mut session = FlashNextSession::open(
        ckpt,
        1024 + generated + 4,
        Some(&crate::MemoryGuard::process()),
    )
    .expect("invariant: session");
    let per_cycle = |g: &Generation| {
        g.accepted.iter().map(|k| k + 1).sum::<usize>() as f64 / g.accepted.len().max(1) as f64
    };
    let restricted = SpecOptions {
        draft_vocab: Some(&mask),
        ..SpecOptions::default()
    };
    for (label, prompt) in &prompts {
        let ar = generate_ar(&mut session, prompt, generated, &[]).expect("invariant: AR");
        let covered = ar.tokens.iter().filter(|&&t| mask[t]).count();
        let full = generate_speculative(
            &mut session,
            prompt,
            generated,
            3,
            &[],
            &SpecOptions::default(),
        )
        .expect("invariant: speculative");
        let sub = generate_speculative(&mut session, prompt, generated, 3, &[], &restricted)
            .expect("invariant: restricted speculative");
        assert_eq!(full.tokens, ar.tokens, "{label}: full drafts ≠ AR");
        assert_eq!(sub.tokens, ar.tokens, "{label}: restricted drafts ≠ AR");
        eprintln!(
            "{label}: AR output covered {covered}/{}; depth 3: {:.2} tokens per cycle (full), {:.2} (restricted)",
            ar.tokens.len(),
            per_cycle(&full),
            per_cycle(&sub)
        );
    }
}

/// Throughput of speculative decoding in single-row steps (step 6 C), published without a gate:
/// without row kernels, a verification of R rows costs R trunk steps, hence an
/// expected throughput below AR. AR and speculative (depths 1 to 3) alternated,
/// 2 repetitions, 256 tokens after a prose prompt (golden 512) then
/// code (code4k-1, 1024 tokens); throughput = tokens / duration after the prompt.
#[test]
#[ignore = "throughput: real weights, idle machine"]
fn bench_speculative_mono_vs_ar() {
    use super::speculative::{generate_ar, generate_speculative};
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return;
    };
    let Some(golden) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN") else {
        return;
    };
    let ids = n2_input_ids(std::path::Path::new(&golden));
    let tokenizer =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).expect("invariant: tokenizer");
    let code_text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/rowsexact/code4k-1.txt"),
    )
    .expect("invariant: fixture");
    let code: Vec<usize> = tokenizer
        .encode(code_text, false)
        .expect("invariant: tokenization")
        .get_ids()
        .iter()
        .take(1024)
        .map(|&t| t as usize)
        .collect();
    let generated = 256;
    let mut session = FlashNextSession::open(
        Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"),
        1024 + generated + 4,
        Some(&crate::MemoryGuard::process()),
    )
    .expect("invariant: session");
    for (label, prompt) in [("prose", ids[..512].to_vec()), ("code", code)] {
        for repeat in 0..2 {
            let ar = generate_ar(&mut session, &prompt, generated, &[]).expect("invariant: AR");
            let ar_rate = ar.tokens.len() as f64 / ar.decode.as_secs_f64();
            let mut line = format!("{label}, repetition {repeat}: AR {ar_rate:.1} tok/s");
            for depth in 1..=3 {
                let spec = generate_speculative(
                    &mut session,
                    &prompt,
                    generated,
                    depth,
                    &[],
                    &super::speculative::SpecOptions::default(),
                )
                .expect("invariant: speculative");
                assert_eq!(spec.tokens, ar.tokens, "{label}: tokens");
                let rate = spec.tokens.len() as f64 / spec.decode.as_secs_f64();
                let per_cycle = spec.accepted.iter().map(|k| k + 1).sum::<usize>() as f64
                    / spec.accepted.len().max(1) as f64;
                line += &format!(
                    "; d{depth} {rate:.1} tok/s ({per_cycle:.2} tokens/cycle, ×{:.2})",
                    rate / ar_rate
                );
            }
            eprintln!("{line}");
        }
    }
    // Cost of an MTP step relative to the AR step (gain model of step 6 D).
    let ar = generate_ar(&mut session, &ids[..512], 64, &[]).expect("invariant: AR");
    let t_ar = ar.decode.as_secs_f64() / ar.tokens.len() as f64;
    let h = vec![0.0_f32; session_width(&session)];
    let started = std::time::Instant::now();
    let steps = 64;
    for &token in &ids[..steps] {
        session
            .mtp_step(super::session::MtpInput::Host(&h), token, false, false)
            .expect("invariant: MTP step");
    }
    let t_mtp = started.elapsed().as_secs_f64() / steps as f64;
    eprintln!(
        "AR step {:.2} ms, MTP step {:.2} ms: T_mtp/T_ar = {:.3}",
        t_ar * 1e3,
        t_mtp * 1e3,
        t_mtp / t_ar
    );
}

/// Step 6 D profile (no gate, synthetic weights): for each matmul
/// of the Flash-Next trunk at its real shapes and bits, a batch of R rows
/// (R = 1..4) against R single-row steps, in normal mode then in strict
/// greedy verification. Publishes the bit-exactness of each row and
/// ρ_brick(R) = batch duration / duration of a single-row step. Each command buffer reads
/// distinct copies of the weight (≥ 512 MiB, GPU buffers checked distinct,
/// one read per copy) to measure from DRAM like decode, and not
/// from the SLC; warm-up then minimum of 3; single-row throughput published in GB/s. The
/// production hc Down (split-K qmv) is measured single-row separately. The u6
/// lm_head (separate row argmax kernel) is outside the profile. The experts are
/// measured in isolation, witnesses of the fused decode MoE kernel.
#[test]
#[ignore = "GPU profile: idle machine"]
fn profile_rows_matmuls_flash_next_shapes() -> Result<()> {
    use crate::metal_backend::{install_verify_greedy_scope, with_verify_strict_override};
    let Some(executor) = executor()? else {
        return Ok(());
    };
    let queue = executor.device().new_command_queue();
    // (name, outputs, inputs, bits, count per trunk step)
    // bits 32: dense f32 weight, witness (2× the bytes) of the bf16 linears.
    let shapes: [(&str, usize, usize, usize, usize); 15] = [
        ("attention q_proj (q + gate)", 12288, 2560, 8, 12),
        ("attention k/v_proj", 512, 2560, 8, 24),
        ("attention o_proj", 2560, 6144, 8, 12),
        ("DeltaNet in_proj_qkv", 10240, 2560, 8, 36),
        ("DeltaNet in_proj_z", 6144, 2560, 8, 36),
        ("DeltaNet out_proj", 2560, 6144, 8, 36),
        ("hc Up", 10240, 320, 8, 96),
        ("expert gate/up (u4)", 640, 2560, 4, 960),
        ("expert down (u4)", 2560, 640, 4, 480),
        ("shared expert gate/up", 640, 2560, 8, 96),
        ("shared expert down", 2560, 640, 8, 48),
        ("hc Down (split-K single-row)", 320, 10240, 8, 97),
        ("indexer index_qk_proj", 640, 2560, 8, 12),
        ("MoE router (bf16)", 512, 2560, 32, 48),
        ("DeltaNet in_proj_a/b (bf16)", 48, 2560, 32, 72),
    ];
    let run = |copies: usize,
               encode: &dyn Fn(&metal::ComputeCommandEncoderRef, usize) -> Result<()>|
     -> Result<f64> {
        let command_buffer = queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        for copy in 0..copies {
            encode(encoder, copy)?;
        }
        encoder.end_encoding();
        let started = std::time::Instant::now();
        commit_and_wait(command_buffer)?;
        Ok(started.elapsed().as_secs_f64() / copies as f64)
    };
    for (name, out_dim, in_dim, bits, per_step) in shapes {
        let mut rng = DeterministicF32::new(0x6d + out_dim as u64);
        let linear = if bits == 32 {
            LinearWeight::Dense(Tensor::from_vec(
                vec![out_dim, in_dim],
                rng.fill(out_dim * in_dim, -0.05, 0.05),
            )?)
        } else {
            LinearWeight::AffineQuantized(affine_quantized(&mut rng, out_dim, in_dim, 0.05, bits)?)
        };
        // Bytes read per step: codes, plus bf16 scales and biases per group.
        let bytes = if bits == 32 {
            out_dim * in_dim * 4
        } else {
            out_dim * in_dim * bits / 8 + out_dim * (in_dim / 64) * 4
        };
        let copies = (512_usize << 20).div_ceil(bytes).clamp(4, 4096);
        let (_linears, weights) = distinct_weights(&executor, &linear, copies)?;
        let weight = &weights[0];
        let x = rng.fill(4 * in_dim, -1.0, 1.0);
        let input = buffer(&executor, &x);
        let mono_in: Vec<_> = (0..4)
            .map(|r| buffer(&executor, &x[r * in_dim..(r + 1) * in_dim]))
            .collect();
        for strict in [false, true] {
            let _greedy = install_verify_greedy_scope(strict);
            with_verify_strict_override(strict, || -> Result<()> {
                let mono_out = zeros(&executor, out_dim);
                let batched_out = zeros(&executor, 4 * out_dim);
                let timed = |rows: usize| -> Result<f64> {
                    let (src, dst) = if rows == 1 {
                        (&mono_in[0], &mono_out)
                    } else {
                        (&input, &batched_out)
                    };
                    run(copies, &|encoder, copy| {
                        executor
                            .encode_matmul_weight_buffers(
                                encoder,
                                src,
                                rows,
                                in_dim,
                                &weights[copy],
                                dst,
                                true,
                            )
                            .map(|_| ())
                    })
                };
                // Warm-up, then minimum of 3 alternating single-row / batch rounds.
                for rows in 1..=4 {
                    timed(rows)?;
                }
                let mut best = [f64::INFINITY; 5];
                for _ in 0..3 {
                    for (rows, best) in best.iter_mut().enumerate().skip(1) {
                        *best = best.min(timed(rows)?);
                    }
                }
                let mono = best[1];
                let mut line = format!(
                    "{name} [{out_dim}×{in_dim}, u{bits}, ×{per_step}/step] {}: single-row {:.1} µs ({:.0} GB/s, {copies} copies)",
                    if strict { "strict" } else { "normal" },
                    mono * 1e6,
                    bytes as f64 / mono / 1e9
                );
                for (rows, &batched) in best.iter().enumerate().skip(2) {
                    let out = zeros(&executor, rows * out_dim);
                    // Exactness: each row against its single-row step.
                    let command_buffer = queue.new_command_buffer();
                    let encoder = command_buffer.new_compute_command_encoder();
                    let singles: Vec<_> = (0..rows).map(|_| zeros(&executor, out_dim)).collect();
                    for r in 0..rows {
                        executor.encode_matmul_weight_buffers(
                            encoder,
                            &mono_in[r],
                            1,
                            in_dim,
                            weight,
                            &singles[r],
                            true,
                        )?;
                    }
                    executor.encode_matmul_weight_buffers(
                        encoder, &input, rows, in_dim, weight, &out, true,
                    )?;
                    encoder.end_encoding();
                    commit_and_wait(command_buffer)?;
                    let all = read_f32_buffer(&out, rows * out_dim)?;
                    let mut exact = true;
                    for (r, single) in singles.iter().enumerate() {
                        let mono = read_f32_buffer(single, out_dim)?;
                        exact &= mono
                            .iter()
                            .zip(&all[r * out_dim..(r + 1) * out_dim])
                            .all(|(a, b)| a.to_bits() == b.to_bits());
                    }
                    line += &format!(
                        " ; R{rows} ρ {:.2}{}",
                        batched / mono,
                        if exact { " exact" } else { " NON exact" }
                    );
                }
                eprintln!("{line}");
                Ok(())
            })?;
        }
    }
    // Production hc Down: split-K u8 qmv of `encode_hc_mix` (same
    // dispatch), single-row; the reduction of the partials stays in the rest of the step.
    let kernels = FlashNextKernels::new(executor.device())?;
    let (out_dim, in_dim) = (320, 10_240);
    let mut rng = DeterministicF32::new(0x6e);
    let linear =
        LinearWeight::AffineQuantized(affine_quantized(&mut rng, out_dim, in_dim, 0.05, 8)?);
    let bytes = out_dim * in_dim + out_dim * (in_dim / 64) * 4;
    let copies = (512_usize << 20).div_ceil(bytes);
    let (_linears, weights) = distinct_weights(&executor, &linear, copies)?;
    let normed = buffer(&executor, &rng.fill(in_dim, -1.0, 1.0));
    let partial = zeros(&executor, out_dim * super::hc::DOWN_CHUNKS);
    let encode = |encoder: &metal::ComputeCommandEncoderRef, copy: usize| -> Result<()> {
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            scales,
            scales_offset,
            biases,
            biases_offset,
            packed_cols,
            groups,
            ..
        } = &weights[copy]
        else {
            return Err(InferError::Config(
                "hc Down: unquantized weight".to_string(),
            ));
        };
        encoder.set_compute_pipeline_state(&kernels.qmv_u8_splitk);
        encoder.set_buffer(0, Some(&normed), 0);
        encoder.set_buffer(1, Some(packed), *packed_offset);
        encoder.set_buffer(2, Some(scales), *scales_offset);
        encoder.set_buffer(3, Some(biases), *biases_offset);
        encoder.set_buffer(4, Some(&partial), 0);
        super::set_value(
            encoder,
            5,
            &[
                out_dim as u32,
                in_dim as u32,
                *packed_cols as u32,
                *groups as u32,
            ],
        );
        super::set_value(encoder, 6, &(super::hc::DOWN_CHUNKS as u32));
        encoder.dispatch_thread_groups(
            metal::MTLSize::new(super::hc::DOWN_CHUNKS as u64, out_dim.div_ceil(8) as u64, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(())
    };
    run(copies, &encode)?;
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        best = best.min(run(copies, &encode)?);
    }
    eprintln!(
        "production hc Down (split-K) [{out_dim}×{in_dim}, u8, ×97/step]: single-row {:.1} µs ({:.0} GB/s, {copies} copies)",
        best * 1e6,
        bytes as f64 / best / 1e9
    );
    Ok(())
}

/// `copies` distinct GPU weights with the same content as `linear`. The
/// buffer cache is indexed by `weight_id` (affine, kept by `clone`) and by
/// address (dense): each copy is a fresh tensor, returned with its buffers
/// to stay alive during the measurement. The GPU addresses are checked
/// distinct.
fn distinct_weights(
    executor: &MetalExecutor,
    linear: &LinearWeight,
    copies: usize,
) -> Result<(Vec<LinearWeight>, Vec<MetalLinearWeightBuffers>)> {
    let linears = (0..copies)
        .map(|_| -> Result<LinearWeight> {
            Ok(match linear {
                LinearWeight::Dense(t) => {
                    LinearWeight::Dense(Tensor::from_vec(t.shape().to_vec(), t.data().to_vec())?)
                }
                LinearWeight::MicroScaled(w) => {
                    LinearWeight::MicroScaled(crate::MicroQuantizedTensor::new(
                        [w.shape()[0], w.shape()[1]],
                        w.packed().to_vec(),
                        w.scales().to_vec(),
                        w.mode(),
                    )?)
                }
                LinearWeight::DenseBf16(t) => LinearWeight::Dense(t.to_tensor()?),
                LinearWeight::DenseShared(t) => LinearWeight::Dense(t.to_tensor()?),
                LinearWeight::AffineQuantized(q) => {
                    LinearWeight::AffineQuantized(AffineQuantizedTensor::new(
                        q.packed_shape(),
                        q.packed_data().to_vec(),
                        Tensor::from_vec(q.scales_shape().to_vec(), q.scales_f32().to_vec())?,
                        Tensor::from_vec(q.biases_shape().to_vec(), q.biases_f32().to_vec())?,
                        q.group_size(),
                        q.bits(),
                    )?)
                }
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let weights = linears
        .iter()
        .map(|l| executor.resolve_linear_weight_buffers(l, "flash_next_profile"))
        .collect::<Result<Vec<_>>>()?;
    let address = |w: &MetalLinearWeightBuffers| match w {
        MetalLinearWeightBuffers::DenseBf16 { rhs, .. }
        | MetalLinearWeightBuffers::Dense { rhs, .. } => rhs.gpu_address(),
        MetalLinearWeightBuffers::AffineQuantized { packed, .. } => packed.gpu_address(),
        MetalLinearWeightBuffers::MicroScaled(weight) => weight.packed.gpu_address(),
    };
    let distinct: std::collections::HashSet<u64> = weights.iter().map(address).collect();
    if distinct.len() != copies {
        return Err(InferError::Metal(format!(
            "profile: {} distinct buffers for {copies} copies",
            distinct.len()
        )));
    }
    Ok((linears, weights))
}

/// hc width of a session (oracles).
fn session_width(session: &FlashNextSession) -> usize {
    session.hc_width()
}

pub(super) type DiagResult = std::result::Result<(), Box<dyn std::error::Error>>;

/// Expert sets `[layer][position]` and the logits of the evaluated rows.
type RoutedRun = (Vec<Vec<Vec<usize>>>, Vec<f32>);

/// Writes raw little-endian f32 values and a `<file>.json` fingerprint (input
/// sequence sha256, length, value count, f32 compute), so that a comparison
/// can refuse stale or mismatched dumps of the same size.
fn write_f32(path: &std::path::Path, values: &[f32], ids: &[usize]) -> DiagResult {
    use sha2::{Digest, Sha256};
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes)?;
    let text = ids
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let digest = Sha256::digest(text.as_bytes());
    let meta = serde_json::json!({
        "ids_sha256": digest.iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "ids_len": ids.len(),
        "values": values.len(),
        "compute_dtype": "f32",
        "source": "saragossa",
    });
    let mut meta_path = path.as_os_str().to_owned();
    meta_path.push(".json");
    std::fs::write(meta_path, serde_json::to_vec_pretty(&meta)?)?;
    Ok(())
}

/// Reads the comma-separated token ids named by `SARAGOSSA_QWEN4_DIAG_IDS`.
pub(super) fn diag_ids() -> std::result::Result<Vec<usize>, Box<dyn std::error::Error>> {
    let path = crate::runtime_flags::env_var_os("SARAGOSSA_QWEN4_DIAG_IDS")
        .ok_or("SARAGOSSA_QWEN4_DIAG_IDS is not set")?;
    read_ids(std::path::Path::new(&path))
}

fn read_ids(path: &std::path::Path) -> std::result::Result<Vec<usize>, Box<dyn std::error::Error>> {
    let mut ids = Vec::new();
    for item in std::fs::read_to_string(path)?.split(',') {
        if !item.trim().is_empty() {
            ids.push(item.trim().parse()?);
        }
    }
    if ids.is_empty() {
        return Err("empty token sequence".into());
    }
    Ok(ids)
}

/// Wall-clock verification cost including staging and read-back, excluding
/// checkpoint restore and accept. The last eight diagnostic ids are the
/// verified tokens; all preceding ids form the checkpoint's prompt.
#[test]
#[cfg(feature = "devtools")]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn profile_qwen4_batched_verify() -> DiagResult {
    use super::session::VERIFY_ROWS;
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    use std::time::{Duration, Instant};

    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("SARAGOSSA_QWEN4EXP_DIR is not set")?;
    let ids = diag_ids()?;
    if ids.len() <= VERIFY_ROWS {
        return Err("diagnostic ids need a prompt followed by eight verification tokens".into());
    }
    let (prompt, tokens) = ids.split_at(ids.len() - VERIFY_ROWS);
    let mut session = FlashNextSession::open(
        Qwen4ExpCheckpoint::open(&dir)?,
        ids.len(),
        Some(&crate::MemoryGuard::process()),
    )?;
    if session.mtp_rows().is_none() {
        return Err("verification profile requires MTP weights".into());
    }
    session.verify_batched = Some(true);
    session.prefill(prompt)?;
    let checkpoint = session.checkpoint(None)?;
    session.step(tokens[0], true, false)?;
    let mut ar = Duration::MAX;
    for _ in 0..7 {
        session.restore(&checkpoint)?;
        let started = Instant::now();
        let _step = session.step(tokens[0], true, false)?;
        ar = ar.min(started.elapsed());
    }
    eprintln!(
        "batched verify: prompt {} tokens, min of 7, wall clock including read-back",
        prompt.len()
    );
    eprintln!("R\tverify ms\tAR step ms\tverify / (R x step)");
    for rows in 1..=VERIFY_ROWS {
        session.restore(&checkpoint)?;
        session.verify(&tokens[..rows])?;
        session.accept(rows - 1)?;
        let mut verify = Duration::MAX;
        for _ in 0..7 {
            session.restore(&checkpoint)?;
            let started = Instant::now();
            let _output = session.verify(&tokens[..rows])?;
            verify = verify.min(started.elapsed());
            session.accept(rows - 1)?;
        }
        eprintln!(
            "{rows}\t{:.3}\t{:.3}\t{:.4}",
            verify.as_secs_f64() * 1e3,
            ar.as_secs_f64() * 1e3,
            verify.as_secs_f64() / (rows as f64 * ar.as_secs_f64()),
        );
    }
    Ok(())
}

/// Per-cycle MTP costs and acceptance, with greedy AR token identity required.
#[test]
#[cfg(feature = "devtools")]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_MTP_PROMPTS"]
fn profile_qwen4_mtp_cycle() -> DiagResult {
    use super::speculative::{generate_ar, generate_speculative, SpecOptions};
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;

    fn mean_median(values: impl Iterator<Item = f64>) -> (f64, f64) {
        let mut values: Vec<_> = values.collect();
        if values.is_empty() {
            return (f64::NAN, f64::NAN);
        }
        values.sort_by(f64::total_cmp);
        let n = values.len();
        (
            values.iter().sum::<f64>() / n as f64,
            (values[(n - 1) / 2] + values[n / 2]) / 2.0,
        )
    }

    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("SARAGOSSA_QWEN4EXP_DIR is not set")?;
    let prompts = std::env::var("SARAGOSSA_QWEN4_MTP_PROMPTS")?;
    let depths = std::env::var("SARAGOSSA_QWEN4_MTP_DEPTHS")
        .unwrap_or_else(|_| "1,2,3".to_string())
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if depths.iter().any(|&d| d >= super::session::VERIFY_ROWS) {
        return Err("MTP cycle depth exceeds verification capacity".into());
    }
    let tokens = std::env::var("SARAGOSSA_QWEN4_MTP_TOKENS")
        .unwrap_or_else(|_| "256".to_string())
        .trim()
        .parse::<usize>()?;
    for path in prompts.split(',').map(str::trim) {
        let path = std::path::Path::new(path);
        let label = path
            .file_name()
            .ok_or("prompt file name missing")?
            .to_string_lossy();
        let prompt = read_ids(path)?;
        let capacity = prompt
            .len()
            .checked_add(tokens)
            .and_then(|n| n.checked_add(8))
            .ok_or("MTP cycle capacity too large")?;
        let mut session = FlashNextSession::open(
            Qwen4ExpCheckpoint::open(&dir)?,
            capacity,
            Some(&crate::MemoryGuard::process()),
        )?;
        if session.mtp_rows().is_none() {
            return Err("MTP cycle profile requires MTP weights".into());
        }
        let ar = generate_ar(&mut session, &prompt, tokens, &[])?;
        let ar_rate = ar.tokens.len() as f64 / ar.decode.as_secs_f64();
        for &depth in &depths {
            let spec = generate_speculative(
                &mut session,
                &prompt,
                tokens,
                depth,
                &[],
                &SpecOptions::default(),
            )?;
            if spec.tokens != ar.tokens {
                return Err(format!("{label}, d{depth}: speculative tokens differ from AR").into());
            }
            let prefix = format!("mtpcycle\t{label}\td{depth}");
            let cycles = &spec.cycles;
            let rate = spec.tokens.len() as f64 / spec.decode.as_secs_f64();
            let per_cycle = mean_median(cycles.iter().map(|c| (c.accepted + 1) as f64)).0;
            eprintln!(
                "{prefix}\trate\ttok_s={rate:.3}\tar_tok_s={ar_rate:.3}\tratio={:.4}\ttokens_per_cycle={per_cycle:.3}\tcycles={}",
                rate / ar_rate,
                cycles.len(),
            );
            let mut hist = vec![0usize; depth + 1];
            let mut reduced = 0;
            for c in cycles {
                if c.depth == depth {
                    hist[c.accepted] += 1;
                } else {
                    reduced += 1;
                }
            }
            let counts = hist
                .iter()
                .enumerate()
                .map(|(k, n)| format!("k{k}={n}"))
                .collect::<Vec<_>>()
                .join("\t");
            eprintln!("{prefix}\thist\t{counts}\treduced={reduced}");
            for i in 1..=depth {
                let accepted = hist[i..].iter().sum::<usize>();
                let reached = hist[i - 1..].iter().sum::<usize>();
                eprintln!(
                    "{prefix}\tcond\ti={i}\taccepted={accepted}\treached={reached}\tp={:.6}",
                    accepted as f64 / reached as f64,
                );
            }
            let phases: Vec<_> = cycles
                .iter()
                .map(|c| {
                    let measured = c.draft + c.verify + c.accept + c.truncate + c.rebuild;
                    [
                        c.draft,
                        c.verify,
                        c.accept,
                        c.truncate,
                        c.rebuild,
                        c.total,
                        c.total.saturating_sub(measured),
                    ]
                })
                .collect();
            for (i, phase) in [
                "draft", "verify", "accept", "truncate", "rebuild", "total", "other",
            ]
            .iter()
            .enumerate()
            {
                let (mean, median) = mean_median(phases.iter().map(|p| p[i].as_secs_f64() * 1e3));
                eprintln!("{prefix}\tphase\t{phase}\tmean_ms={mean:.3}\tmedian_ms={median:.3}");
            }
            let draft_step = mean_median(
                cycles
                    .iter()
                    .map(|c| c.draft.as_secs_f64() * 1e3 / c.depth.max(1) as f64),
            )
            .0;
            let rebuild_step = mean_median(
                cycles
                    .iter()
                    .filter(|c| c.accepted > 0)
                    .map(|c| c.rebuild.as_secs_f64() * 1e3 / c.accepted as f64),
            )
            .0;
            eprintln!(
                "{prefix}\tmtp\tdraft_mean_ms_per_step={draft_step:.3}\trebuild_mean_ms_per_step={rebuild_step:.3}"
            );
            for k in 0..=depth {
                let group: Vec<_> = cycles.iter().filter(|c| c.accepted == k).collect();
                let verify = mean_median(group.iter().map(|c| c.verify.as_secs_f64() * 1e3)).0;
                let accept = mean_median(group.iter().map(|c| c.accept.as_secs_f64() * 1e3)).0;
                eprintln!(
                    "{prefix}\tverify_by_k\tk={k}\tcycles={}\tverify_mean_ms={verify:.3}\taccept_mean_ms={accept:.3}",
                    group.len(),
                );
            }
        }
    }
    Ok(())
}

fn diag_out() -> std::result::Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    Ok(std::env::var_os("SARAGOSSA_QWEN4_DIAG_OUT")
        .ok_or("SARAGOSSA_QWEN4_DIAG_OUT is not set")?
        .into())
}

/// Diagnostic for the Qwen4-35B MLX divergence: dumps, at the last prompt
/// position, the per-layer residual and the logits of the resident Metal path
/// (prompt replayed token by token) and, with `SARAGOSSA_QWEN4_DIAG_CPU=1`, of
/// the cache-free CPU reference.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS, SARAGOSSA_QWEN4_DIAG_OUT"]
fn qwen4_layer_dump_last_position() -> DiagResult {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return Ok(());
    };
    let ids = diag_ids()?;
    let out = diag_out()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    ckpt.config.mtp_layers = 0;
    let mut session =
        FlashNextSession::open(ckpt, ids.len(), Some(&crate::MemoryGuard::process()))?;
    for &id in prefix {
        session.replay(id)?;
    }
    let step = session.step(last, true, true)?;
    write_f32(
        &out.join("metal-logits.f32"),
        &step.logits.ok_or("missing logits")?,
        &ids,
    )?;
    let layers = step.layers.ok_or("missing layers")?;
    write_f32(&out.join("metal-layers.f32"), &layers.concat(), &ids)?;
    drop(session);
    if crate::runtime_flags::env_var("SARAGOSSA_QWEN4_DIAG_CPU").as_deref() != Some("1") {
        return Ok(());
    }
    let reference = crate::qwen4_exp::Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&dir)?);
    let mut h = reference.embed(&ids)?;
    let mut rows = Vec::new();
    for index in 0..layers.len() {
        h = reference.layer(index, &h, &ids)?.hidden;
        rows.extend_from_slice(h.last_row()?);
    }
    write_f32(&out.join("cpu-layers.f32"), &rows, &ids)?;
    let logits = reference.logits(&reference.final_mixer(&h)?)?;
    write_f32(&out.join("cpu-logits.f32"), logits.last_row()?, &ids)?;
    Ok(())
}

/// Teacher-forced logits for the Qwen4-35B MLX comparison: the sequence in
/// `SARAGOSSA_QWEN4_DIAG_IDS` is fed as is, and the logits of its last
/// `SARAGOSSA_QWEN4_DIAG_ROWS` input positions are written as `[rows, vocab]`
/// for the resident Metal path and, with `SARAGOSSA_QWEN4_DIAG_CPU=1`, for the
/// cache-free CPU reference. `SARAGOSSA_QWEN4_DIAG_PREFILL_ROWS` feeds the
/// unevaluated prefix through the row prefill at that chunk size.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS, SARAGOSSA_QWEN4_DIAG_ROWS, SARAGOSSA_QWEN4_DIAG_OUT"]
fn qwen4_teacher_forced_logits() -> DiagResult {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return Ok(());
    };
    let ids = diag_ids()?;
    let rows: usize = crate::runtime_flags::env_var("SARAGOSSA_QWEN4_DIAG_ROWS")
        .and_then(|v| v.parse().ok())
        .ok_or("SARAGOSSA_QWEN4_DIAG_ROWS is not set")?;
    assert!(
        (1..=ids.len()).contains(&rows),
        "invariant: 1 <= rows <= sequence"
    );
    let out = diag_out()?;
    let first = ids.len() - rows;
    let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    ckpt.config.mtp_layers = 0;
    let mut session =
        FlashNextSession::open(ckpt, ids.len(), Some(&crate::MemoryGuard::process()))?;
    // With SARAGOSSA_QWEN4_DIAG_PREFILL_ROWS, the unevaluated prefix goes
    // through the row prefill at that chunk size instead of the replay.
    let prefill_rows: Option<usize> =
        match crate::runtime_flags::env_var("SARAGOSSA_QWEN4_DIAG_PREFILL_ROWS") {
            Some(v) => Some(v.parse()?),
            None => None,
        };
    if let Some(r) = prefill_rows {
        session.prefill_with_rows(&ids[..first], r)?;
    }
    let mut logits = Vec::new();
    for (position, &id) in ids.iter().enumerate() {
        if position < first {
            if prefill_rows.is_none() {
                session.replay(id)?;
            }
        } else {
            let step = session.step(id, true, false)?;
            logits.extend(step.logits.ok_or("missing logits")?);
        }
    }
    write_f32(&out.join("metal-tf-logits.f32"), &logits, &ids)?;
    drop(session);
    if crate::runtime_flags::env_var("SARAGOSSA_QWEN4_DIAG_CPU").as_deref() != Some("1") {
        return Ok(());
    }
    let reference = crate::qwen4_exp::Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&dir)?);
    let all = reference.forward_logits(&ids)?;
    let vocab = all.data().len() / ids.len();
    write_f32(
        &out.join("cpu-tf-logits.f32"),
        &all.data()[first * vocab..],
        &ids,
    )?;
    Ok(())
}

/// Prints, for each position of the sequence in `SARAGOSSA_QWEN4_DIAG_IDS`
/// from `SARAGOSSA_QWEN4_DIAG_FROM` on, the smallest router top-k margin over
/// all layers of the CPU reference and the layer where it occurs: a margin
/// near zero marks a position where the expert set can flip between backends.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS, SARAGOSSA_QWEN4_DIAG_FROM"]
fn qwen4_router_margins() -> DiagResult {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return Ok(());
    };
    let ids = diag_ids()?;
    let from: usize = crate::runtime_flags::env_var("SARAGOSSA_QWEN4_DIAG_FROM")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let reference = crate::qwen4_exp::Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&dir)?);
    let mut h = reference.embed(&ids)?;
    let mut best = vec![(f32::INFINITY, 0usize); ids.len()];
    for index in 0..reference.checkpoint().config.layer_kinds.len() {
        let layer = reference.layer(index, &h, &ids)?;
        for (slot, &margin) in best.iter_mut().zip(&layer.routing_margins) {
            if margin < slot.0 {
                *slot = (margin, index);
            }
        }
        h = layer.hidden;
    }
    for (position, (margin, layer)) in best.iter().enumerate().skip(from) {
        println!("position {position} min_margin {margin:.3e} layer {layer}");
    }
    Ok(())
}

/// Routing proof for the Qwen4-35B Metal/CPU divergence. Runs the CPU
/// reference over the sequence (expert sets, router margins, logits of the
/// last `SARAGOSSA_QWEN4_DIAG_ROWS` rows), then the resident Metal path twice:
/// natively, capturing its expert sets, and with every expert set imposed from
/// the CPU. Writes `routing-proof.json`, `cpu-tf-logits.f32`,
/// `metal-tf-logits.f32` and `metal-forced-tf-logits.f32`.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS, SARAGOSSA_QWEN4_DIAG_ROWS, SARAGOSSA_QWEN4_DIAG_OUT"]
fn qwen4_routing_proof() -> DiagResult {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return Ok(());
    };
    let ids = diag_ids()?;
    let out = diag_out()?;
    let rows: usize = crate::runtime_flags::env_var("SARAGOSSA_QWEN4_DIAG_ROWS")
        .and_then(|v| v.parse().ok())
        .ok_or("SARAGOSSA_QWEN4_DIAG_ROWS is not set")?;
    if !(1..=ids.len()).contains(&rows) {
        return Err("rows must be in 1..=sequence length".into());
    }
    let first = ids.len() - rows;

    // CPU reference: sets[layer][position], margins[layer][position].
    let reference = crate::qwen4_exp::Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&dir)?);
    let layer_count = reference.checkpoint().config.layer_kinds.len();
    let mut cpu_sets = Vec::with_capacity(layer_count);
    let mut margins = Vec::with_capacity(layer_count);
    let mut logit_margins = Vec::with_capacity(layer_count);
    let mut h = reference.embed(&ids)?;
    for index in 0..layer_count {
        let layer = reference.layer(index, &h, &ids)?;
        cpu_sets.push(layer.routing);
        margins.push(layer.routing_margins);
        logit_margins.push(layer.routing_logit_margins);
        h = layer.hidden;
    }
    let logits = reference.logits(&reference.final_mixer(&h)?)?;
    let vocab = logits.data().len() / ids.len();
    write_f32(
        &out.join("cpu-tf-logits.f32"),
        &logits.data()[first * vocab..],
        &ids,
    )?;
    drop((reference, h, logits));

    let run = |force: bool| -> std::result::Result<RoutedRun, Box<dyn std::error::Error>> {
        let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
        ckpt.config.mtp_layers = 0;
        let mut session =
            FlashNextSession::open(ckpt, ids.len(), Some(&crate::MemoryGuard::process()))?;
        let mut sets = vec![Vec::with_capacity(ids.len()); layer_count];
        let mut out_logits = Vec::new();
        for (position, &id) in ids.iter().enumerate() {
            if force {
                session.forced_routing = (0..layer_count)
                    .map(|l| Some(cpu_sets[l][position].iter().map(|&e| e as u32).collect()))
                    .collect();
            }
            let step = session.step(id, position >= first, true)?;
            let routing = step.routing.ok_or("missing routing capture")?;
            for (layer, experts) in routing.into_iter().enumerate() {
                let mut experts: Vec<usize> = experts.into_iter().map(|e| e as usize).collect();
                experts.sort_unstable();
                sets[layer].push(experts);
            }
            if let Some(row) = step.logits {
                out_logits.extend(row);
            }
        }
        Ok((sets, out_logits))
    };

    let (metal_sets, metal_logits) = run(false)?;
    write_f32(&out.join("metal-tf-logits.f32"), &metal_logits, &ids)?;
    let mut divergence = None;
    'scan: for position in 0..ids.len() {
        for layer in 0..layer_count {
            if metal_sets[layer][position] != cpu_sets[layer][position] {
                divergence = Some((position, layer));
                break 'scan;
            }
        }
    }
    let before = |position: usize, layer: usize, p: usize, l: usize| {
        p < position || (p == position && l < layer)
    };
    let (near_ties_before, min_margin_before, min_logit_margin_before) = match divergence {
        Some((p0, l0)) => {
            let mut count = 0usize;
            let mut min = f32::INFINITY;
            let mut min_logit = f32::INFINITY;
            for (layer, (row, logit_row)) in margins.iter().zip(&logit_margins).enumerate() {
                for (position, (&margin, &logit)) in row.iter().zip(logit_row).enumerate() {
                    if before(p0, l0, position, layer) {
                        min = min.min(margin);
                        min_logit = min_logit.min(logit);
                        count += usize::from(margin <= 1e-6);
                    }
                }
            }
            (count, min, min_logit)
        }
        None => (0, f32::INFINITY, f32::INFINITY),
    };

    let (_, forced_logits) = run(true)?;
    write_f32(
        &out.join("metal-forced-tf-logits.f32"),
        &forced_logits,
        &ids,
    )?;
    let report = serde_json::json!({
        "positions": ids.len(),
        "layers": layer_count,
        "first_divergence": divergence.map(|(p, l)| serde_json::json!({
            "position": p,
            "layer": l,
            "cpu_margin": margins[l][p],
            "cpu_logit_margin": logit_margins[l][p],
            "cpu_set": cpu_sets[l][p],
            "metal_set": metal_sets[l][p],
        })),
        "near_ties_before_without_flip": near_ties_before,
        "min_margin_before": if min_margin_before.is_finite() { Some(min_margin_before) } else { None },
        "min_logit_margin_before": if min_logit_margin_before.is_finite() { Some(min_logit_margin_before) } else { None },
    });
    std::fs::write(
        out.join("routing-proof.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}

fn prefill_diag_session(dir: &std::path::Path, capacity: usize) -> Result<FlashNextSession> {
    let mut ckpt = crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint::open(dir)?;
    ckpt.config.mtp_layers = 0;
    FlashNextSession::open(ckpt, capacity, Some(&crate::MemoryGuard::process()))
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_PREFILL_FAST=0, optional SARAGOSSA_QWEN4_MTP_PROMPTS"]
fn qwen4_prefill_fast_greedy_logits_are_finite() -> DiagResult {
    use super::session::MtpInput;
    use super::speculative::{generate_speculative, SpecOptions};
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;

    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing SARAGOSSA_QWEN4EXP_DIR")?;
    const ROWS: usize = 1024;
    const STEPS: usize = 8;
    assert!(
        !crate::runtime_flags::qwen4_prefill_fast(),
        "the reference run requires SARAGOSSA_QWEN4_PREFILL_FAST=0"
    );
    let mut prompts = Vec::new();
    if let Some(paths) = crate::runtime_flags::env_var("SARAGOSSA_QWEN4_MTP_PROMPTS") {
        for path in paths.split(',').map(str::trim) {
            let ids = read_ids(std::path::Path::new(path))?;
            assert!(!prompts.iter().any(|(_, p)| p == &ids), "duplicate {path}");
            prompts.push((Some(path.to_owned()), ids));
        }
        let mut lengths: Vec<_> = prompts.iter().map(|(_, p)| p.len()).collect();
        lengths.sort_unstable();
        assert_eq!(lengths, [512, 512, 4096, 4096], "MTP prompt lengths");
    }
    for n in [2047, 1025] {
        prompts.push((None, (0..256).cycle().take(n + 1).collect()));
    }
    let mut failures = Vec::new();
    for (path, prompt) in prompts {
        let (seed, prefix) = prompt.split_last().ok_or("missing prompt seed")?;
        let n = prefix.len();
        let label = path.as_deref().unwrap_or("trunk");
        let open = || {
            if path.is_some() {
                FlashNextSession::open(
                    Qwen4ExpCheckpoint::open(&dir)?,
                    n + STEPS,
                    Some(&crate::MemoryGuard::process()),
                )
            } else {
                prefill_diag_session(&dir, n + STEPS)
            }
        };
        let prefill = |session: &mut FlashNextSession, arm: &str| -> DiagResult {
            if path.is_some() {
                // Leave the last prompt token for step() to read back its logits.
                if crate::runtime_flags::qwen4_prefill_fast() {
                    session.begin_prompt(false)?;
                    session.prefill_mtp(&prompt)?;
                    assert_eq!(
                        session.guarded_chunk_rows,
                        n.min(crate::qwen4_generation::PREFIX_CHUNK_ROWS)
                    );
                } else {
                    // Replay the prefix, then pair its final residual with the seed.
                    let replay =
                        generate_speculative(session, prefix, 1, 1, &[], &SpecOptions::default())?;
                    let h = replay.residuals.last().ok_or("missing prefix residual")?;
                    session.mtp_step(MtpInput::Host(h), *seed, false, false)?;
                    assert_eq!(session.guarded_chunk_rows, 0);
                }
                assert_eq!(session.position(), n);
                assert_eq!(session.mtp_rows(), Some(n));
                println!(
                    "{label} {arm} rows={} mtp_rows={n}",
                    session.guarded_chunk_rows
                );
                return Ok(());
            }
            session.prefill_with_rows(prefix, ROWS)?;
            if session.guarded_chunk_rows != ROWS {
                let shape = |rows| {
                    prefix
                        .chunks(rows)
                        .map(|chunk| chunk.len())
                        .collect::<Vec<_>>()
                };
                let expected = shape(ROWS);
                let observed = shape(session.guarded_chunk_rows);
                return Err(format!(
                    "{arm}, N={n}: memory guard changed prefill chunk shape from {expected:?} to {observed:?}"
                )
                .into());
            }
            Ok(())
        };
        let reference = {
            let mut session = open()?;
            prefill(&mut session, "flag-off reference")?;
            let mut input = *seed;
            let mut reference = Vec::with_capacity(STEPS);
            for step in 0..STEPS {
                let output = session.step(input, true, false)?;
                let logits = output.logits.ok_or("missing logits")?;
                assert!(
                    !logits.is_empty() && logits.iter().all(|v| v.is_finite()),
                    "invalid flag-off logits, N={n}, step={step}"
                );
                reference.push((input, output.argmax, logits));
                input = output.argmax as usize;
            }
            reference
        };
        for fast in [false, true] {
            crate::runtime_flags::with_qwen4_prefill_fast(fast, || -> DiagResult {
                let mut session = open()?;
                prefill(&mut session, if fast { "FAST" } else { "forced-off" })?;
                let mut first_divergence = None;
                let mut max_kl = 0.0_f64;
                // Feed the flag-off greedy continuation to keep both histories aligned.
                for (step, (input, expected, off)) in reference.iter().enumerate() {
                    let output = session.step(*input, true, false)?;
                    let logits = output.logits.ok_or("missing logits")?;
                    assert_eq!(logits.len(), off.len(), "fast={fast}, N={n}, step={step}");
                    if fast {
                        assert!(
                            logits.iter().all(|v| v.is_finite()),
                            "invalid FAST logits, N={n}, step={step}"
                        );
                        let max_abs = off
                            .iter()
                            .zip(&logits)
                            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
                            .fold(0.0, f64::max);
                        let kl = kl_logits(off, &logits);
                        println!("{label} N={n}, step={step}, max |diff|={max_abs:.6e}, KL(off || FAST)={kl:.6e} nat");
                        assert!(kl.is_finite(), "{label} step={step} KL={kl}");
                        max_kl = max_kl.max(kl);
                        if output.argmax != *expected {
                            first_divergence.get_or_insert((step, *expected, output.argmax));
                        }
                        if kl >= 0.05 {
                            failures.push(format!("{label} N={n} step={step} KL={kl} nat"));
                        }
                    } else {
                        assert_eq!(output.argmax, *expected, "{label} forced-off step={step}");
                        let mismatch = off
                            .iter()
                            .zip(&logits)
                            .position(|(a, b)| a.to_bits() != b.to_bits());
                        assert_eq!(
                            mismatch, None,
                            "flag-off vs forced-off logit index, N={n}, step={step}"
                        );
                    }
                }
                if fast {
                    println!("{label} N={n} forced_steps={STEPS} max_kl={max_kl:.6e} nat first_divergence(step,off,fast)={first_divergence:?}");
                }
                Ok(())
            })?;
        }
    }
    assert!(
        failures.is_empty(),
        "KL must stay below 0.05 nat: {failures:?}"
    );
    Ok(())
}

/// Row prefill identity on real weights: for each chunk size in
/// `SARAGOSSA_QWEN4_PREFILL_ROWS_LIST` (default 2,4,8,16,32,256), the state after
/// `prefill_with_rows` on the sequence minus its last id is compared bit for
/// bit with the token-by-token replay, then the logits of a step on the last
/// id. Prints the result per chunk size and fails on any difference. The
/// exact NA GEMM, dense Steel attention and FAST are disabled for this oracle.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS"]
fn qwen4_prefill_rows_match_replay() -> DiagResult {
    crate::runtime_flags::with_qwen4_prefill_fast(false, || {
        crate::metal_backend::with_na_exact_variant(None, || {
            super::qsa_rows::with_qsa_dense_steel(false, qwen4_prefill_rows_match_replay_off)
        })
    })
}

fn qwen4_prefill_rows_match_replay_off() -> DiagResult {
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return Ok(());
    };
    let ids = diag_ids()?;
    let sizes: Vec<usize> = crate::runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS_LIST")
        .unwrap_or_else(|| "2,4,8,16,32,256".into())
        .split(',')
        .map(|s| s.trim().parse())
        .collect::<std::result::Result<_, _>>()?;
    let (&last, prefix) = ids.split_last().ok_or("empty sequence")?;
    let open = || prefill_diag_session(&dir, ids.len());
    let mut reference = open()?;
    let started = std::time::Instant::now();
    reference.prefill_with_rows(prefix, 1)?;
    let replay_s = started.elapsed().as_secs_f64();
    let expected = reference.state_digest()?;
    let expected_logits = reference
        .step(last, true, false)?
        .logits
        .ok_or("missing logits")?;
    drop(reference);
    let mut failures = Vec::new();
    for rows in sizes {
        if prefix.len() < rows {
            println!(
                "rows {rows}: prefix of {} ids, a single shorter chunk",
                prefix.len()
            );
        }
        let mut session = open()?;
        let started = std::time::Instant::now();
        session.prefill_with_rows(prefix, rows)?;
        let prefill_s = started.elapsed().as_secs_f64();
        let digest = session.state_digest()?;
        let differing = digest
            .bits
            .iter()
            .zip(&expected.bits)
            .filter(|(a, b)| a != b)
            .count()
            + digest.bits.len().abs_diff(expected.bits.len());
        let logits = session
            .step(last, true, false)?
            .logits
            .ok_or("missing logits")?;
        let max_abs = logits
            .iter()
            .zip(&expected_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "rows {rows}: prefill {prefill_s:.2} s (replay {replay_s:.2} s, x{:.2}), state words differing {differing}/{}, logits max |diff| {max_abs:e}",
            replay_s / prefill_s,
            expected.bits.len()
        );
        if differing != 0 || max_abs != 0.0 {
            failures.push(rows);
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!("row prefill differs from replay for rows {failures:?}").into())
    }
}

/// GPU profile per brick of the row prefill (`SARAGOSSA_FLASH_NEXT_PROFILE=1`)
/// on the sequence in `SARAGOSSA_QWEN4_DIAG_IDS`, in chunks of
/// `SARAGOSSA_QWEN4_PREFILL_ROWS` rows (2048 with FAST, 1024 otherwise). Mode 2 adds each brick's
/// union and overlap, the sampled step wall, and stages with ms/token,
/// encoders/step and dispatches/step (one step per chunk).
/// Single-token tails use the resident decode stage labels.
/// Stages share their brick's timestamp pairs; dispatch counts need
/// `SARAGOSSA_RUST_DECODE_PROFILE=1`.
#[cfg(feature = "devtools")]
#[test]
#[ignore = "profile: real weights, idle machine"]
fn profile_qwen4_row_prefill() -> DiagResult {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR") else {
        return Ok(());
    };
    let ids = diag_ids()?;
    let rows = super::session::prefill_rows();
    let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    ckpt.config.mtp_layers = 0;
    let mut session =
        FlashNextSession::open(ckpt, ids.len(), Some(&crate::MemoryGuard::process()))?;
    session
        .profiler_mut()
        .ok_or("SARAGOSSA_FLASH_NEXT_PROFILE=1 or 2 required")?
        .clear();
    use crate::runtime_flags as flags;
    let before = crate::metal_backend::moe_seg_calls();
    super::qsa_rows::take_onepass_rows();
    let started = std::time::Instant::now();
    let paths =
        crate::metal_backend::capture_dispatch_paths(|| session.prefill_with_rows(&ids, rows))?;
    let wall = started.elapsed().as_secs_f64();
    let actual = session.guarded_chunk_rows.max(1);
    let calls = crate::metal_backend::moe_seg_calls() - before;
    let onepass = super::qsa_rows::take_onepass_rows();
    let layers = session.deltanet_and_moe();
    let chunks = |min| ids.chunks(actual).filter(|c| c.len() >= min).count();
    let fast = flags::qwen4_prefill_fast();
    let [scan, prework] = flags::qwen4_dn_requested();
    if fast && flags::env_flag("SARAGOSSA_QWEN4_PREFILL_COOP", true) {
        let coop = paths
            .iter()
            .filter(|p| p.starts_with("moe_shared_rows_coop "))
            .count();
        assert!(coop > 0, "no eligible FAST cooperative prefill dispatch");
        assert_eq!(
            coop,
            layers.moe.len() * chunks(2),
            "FAST cooperative prefill fallback"
        );
    }
    for (name, requested, min) in [
        ("dn_pipelined ", scan, 2),
        ("dn_prework ", prework, 3),
        ("dn_norm_gate ", prework, 3),
    ] {
        let count = paths.iter().filter(|path| path.starts_with(name)).count();
        assert_eq!(
            count,
            if requested {
                layers.linear.len() * chunks(min)
            } else {
                0
            },
            "{name}"
        );
        assert!(!requested || count > 0, "no eligible {name} dispatch");
    }
    assert_eq!(
        onepass > 0,
        flags::qwen4_qsa_onepass_requested(),
        "QSA path"
    );
    assert_eq!(calls > 0, flags::qwen4_moe_seg_requested(), "MoE path");
    if flags::qwen4_moe_seg_requested() {
        assert_eq!(
            calls,
            layers.moe.len() * chunks(1024),
            "segmented MoE fallback"
        );
        println!("MoE segments: {calls} calls, guarded rows={actual}");
    }
    println!("prefill_dispatch fast={fast} seg_calls={calls} onepass_rows={onepass} dn_scan={scan} dn_prework={prework}");
    let expected = rows.max(1).min(ids.len());
    if actual != expected {
        eprintln!("warning: memory guard changed prefill rows from {expected} to {actual}");
    }
    let profiler = session.profiler_mut().ok_or("profile")?;
    profiler.report_moe_windows(ids.len());
    let report = profiler.report();
    let stages = profiler.stages_enabled();
    let steps = profiler.steps();
    let chunks = steps as f64;
    let tail = ids.len() % actual;
    let invalid = profiler.invalid_pairs();
    let valid = profiler.valid_pairs();
    println!("prefill_partition requested={rows} actual={actual} steps={steps} tail={tail} invalid_pairs={invalid} valid_pairs={valid}");
    if steps == 0 || valid == 0 {
        return Err("no valid prefill timestamps".into());
    }
    let scale = chunks / ids.len() as f64;
    report.print_header(
        format!(
            "prefill {} tokens, rows {actual}: {wall:.6} s wall, GPU {}{}",
            ids.len(),
            super::profile::timing(report.sum_ms_per_step * scale, invalid, "token"),
            report.sum_suffix(),
        ),
        |line| println!("{line}"),
    );
    if let Some(span) = report.wall_ms_per_step.filter(|_| invalid == 0) {
        println!(
            "  GPU step wall {span:.6} ms/step, {:.6} ms/token",
            span * scale
        );
    }
    for row in report.rows {
        println!(
            "  {:<24} {}{}",
            row.brick.label(),
            super::profile::timing(row.ms_per_step * scale, row.invalid_pairs, "token"),
            row.occupancy_suffix(stages, scale, "token"),
        );
        for stage in row.stages {
            println!("{}", stage.per_token_line(scale));
        }
    }
    Ok(())
}

/// GPU brick/stage costs of resident AR and the MTP/DFlash row verifier.
/// Setup, warmups, checkpoint restore and accept are outside the profile.
#[cfg(feature = "devtools")]
#[test]
#[ignore = "profile: real weights, idle machine, SARAGOSSA_FLASH_NEXT_PROFILE=1 or 2"]
fn profile_qwen4_decode_verify() -> DiagResult {
    use super::session::VERIFY_ROWS;
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    use std::time::{Duration, Instant};

    if !super::profile::profile_requested() {
        return Err("SARAGOSSA_FLASH_NEXT_PROFILE=1 or 2 required".into());
    }
    let steps: usize = crate::runtime_flags::env_var("SARAGOSSA_QWEN4_PROFILE_STEPS")
        .unwrap_or_else(|| "64".into())
        .trim()
        .parse()?;
    if steps == 0 {
        return Err("SARAGOSSA_QWEN4_PROFILE_STEPS must be positive".into());
    }
    let sizes: Vec<usize> = crate::runtime_flags::env_var("SARAGOSSA_QWEN4_PROFILE_VERIFY_ROWS")
        .unwrap_or_else(|| "1,2,4,8".into())
        .split(',')
        .map(|value| value.trim().parse())
        .collect::<std::result::Result<_, _>>()?;
    if sizes.is_empty() || sizes.iter().any(|&r| !(1..=VERIFY_ROWS).contains(&r)) {
        return Err(format!("verification rows must be in 1..={VERIFY_ROWS}").into());
    }
    // The dot4 preset forces session.verify back to replay; do not silently
    // report that as the batched verification path requested here.
    if crate::KernelProfile::for_legacy_executor().qmv_u8_dot4 {
        return Err("row verification profile requires the dot4 preset disabled".into());
    }
    let ids = if crate::runtime_flags::env_var_os("SARAGOSSA_QWEN4_DIAG_IDS").is_some() {
        diag_ids()?
    } else {
        println!("SARAGOSSA_QWEN4_DIAG_IDS unset: synthetic context of 4096 token ids (1)");
        vec![1; 4096]
    };
    let (&last, prefix) = ids.split_last().ok_or("empty diagnostic context")?;
    let max_rows = sizes.iter().copied().max().ok_or("empty row list")?;
    let capacity = ids
        .len()
        .checked_add(steps.max(max_rows))
        .ok_or("profile capacity overflow")?;
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("SARAGOSSA_QWEN4EXP_DIR is not set")?;
    let guard = crate::MemoryGuard::process();
    let dflash = crate::runtime_flags::qwen4_dflash_dir().is_some();
    let mut checkpoint = Qwen4ExpCheckpoint::open(&dir)?;
    if dflash {
        checkpoint.config.mtp_layers = 0;
    }
    let mut session = FlashNextSession::open(checkpoint, capacity, Some(&guard))?;
    // DFlash uses the same verifier without loading an MTP head. If requested,
    // capture the same HC taps, but leave proposal and append out of the probe.
    if dflash {
        session.enable_dflash_taps(&super::dflash::TARGET_TAPS)?;
        session.set_dflash_readback(false)?;
    } else if session.mtp_rows().is_none() {
        return Err(
            "verification profile requires MTP weights or SARAGOSSA_QWEN4_DFLASH_DIR".into(),
        );
    }
    session.verify_batched = Some(true);
    // NOTE: Profile the same eligible calls as greedy AR and depth-one
    // verification. DFlash and wider verify windows keep the legacy path.
    let ar_step = |session: &mut FlashNextSession, token| {
        session.with_moe_decode(!dflash, |s| s.step(token, false, false))
    };
    // Prefill's last token produces the pending greedy token at exactly the
    // requested context length. FAST is allowed only on the prefill prefix.
    let seed = session.without_profiling(|session| {
        session.prefill(prefix)?;
        Ok(ar_step(session, last)?.argmax as usize)
    })?;
    let checkpoint = session.checkpoint(Some(&guard))?;
    let tokens = session.without_profiling(|session| {
        let mut next = seed;
        let mut tokens = Vec::with_capacity(max_rows);
        for _ in 0..max_rows {
            tokens.push(next);
            next = ar_step(session, next)?.argmax as usize;
        }
        Ok(tokens)
    })?;
    session.restore(&checkpoint)?;
    session.profiler_mut().ok_or("missing profiler")?.clear();
    let mut next = seed;
    let started = Instant::now();
    for _ in 0..steps {
        next = ar_step(&mut session, next)?.argmax as usize;
    }
    let wall = started.elapsed();
    let ar = print_decode_verify_profile(
        &mut session,
        &format!("AR after {} tokens, {steps} steps", ids.len()),
        "token",
        steps,
        wall,
        None,
    )?;
    for rows in sizes {
        let verify = |session: &mut FlashNextSession| {
            session.with_moe_decode(!dflash && rows == 2, |s| {
                s.verify_readback(&tokens[..rows], false)
            })
        };
        session.restore(&checkpoint)?;
        session.without_profiling(|session| {
            verify(session)?;
            session.accept(rows - 1)
        })?;
        session.profiler_mut().ok_or("missing profiler")?.clear();
        let mut wall = Duration::ZERO;
        for _ in 0..steps {
            session.restore(&checkpoint)?;
            let started = Instant::now();
            verify(&mut session)?;
            wall += started.elapsed();
            session.accept(rows - 1)?;
        }
        print_decode_verify_profile(
            &mut session,
            &format!("verify after {} tokens, R={rows}, {steps} calls", ids.len()),
            "verify",
            steps,
            wall,
            ar,
        )?;
    }
    Ok(())
}

/// Same nested brick/stage layout as the row-prefill profile. A verify step
/// is a whole call. Mode 2 compares its sampled GPU span to one AR token's span.
#[cfg(feature = "devtools")]
fn print_decode_verify_profile(
    session: &mut FlashNextSession,
    label: &str,
    unit: &str,
    steps: usize,
    wall: std::time::Duration,
    ar_ms: Option<f64>,
) -> std::result::Result<Option<f64>, Box<dyn std::error::Error>> {
    let profiler = session.profiler_mut().ok_or("missing profiler")?;
    if profiler.steps() != steps as u64 {
        return Err(format!("expected {steps} profile steps, got {}", profiler.steps()).into());
    }
    let invalid = profiler.invalid_pairs();
    let stages = profiler.stages_enabled();
    println!(
        "{label}: invalid_pairs={invalid} valid_pairs={}",
        profiler.valid_pairs()
    );
    let report = profiler.report();
    let comparison_ms = report.comparison_ms_per_step();
    if comparison_ms <= 0.0 || !comparison_ms.is_finite() {
        return Err(format!(
            "{label}: GPU timestamps did not produce a positive duration ({} invalid pairs)",
            profiler.invalid_pairs()
        )
        .into());
    }
    report.print_header(
        format!(
            "{label}: {:.3} ms/{unit} wall (profiled), GPU {}{}, {:.2} dispatches/step",
            wall.as_secs_f64() * 1e3 / steps as f64,
            super::profile::timing(report.sum_ms_per_step, invalid, unit),
            report.sum_suffix(),
            report.dispatches_per_step,
        ),
        |line| println!("{line}"),
    );
    if let Some(span) = report.wall_ms_per_step.filter(|_| invalid == 0) {
        println!("  GPU step wall {span:.6} ms/step");
    }
    let complete = (invalid == 0).then_some(comparison_ms);
    if let Some((comparison_ms, ar)) = complete.zip(ar_ms) {
        let basis = if stages { " (step wall)" } else { "" };
        let ratio = comparison_ms / ar;
        println!("  GPU verify / one AR token: {ratio:.3}x{basis}");
    }
    for row in report.rows {
        println!(
            "  {:<24} {}{}",
            row.brick.label(),
            super::profile::timing(row.ms_per_step, row.invalid_pairs, unit),
            row.occupancy_suffix(stages, 1.0, unit),
        );
        for stage in row.stages {
            println!("{}", stage.line(1.0, unit));
        }
    }
    Ok(complete)
}

mod gpu_sections;

#[test]
fn disabled_dispatch_helpers_never_read_observation_statics() {
    use crate::chrome_trace::paths::Choice;
    use crate::metal_backend::observer::{take_reads, Active, DispatchEncoder, Observer};
    use crate::metal_backend::{profile_dispatch_shape, trace_dispatch_path, DispatchProfileShape};
    use std::cell::Cell;

    // Replace only the final Metal call. The production dispatch helpers
    // and selector hooks are identical to the ones used by a trunk step.
    struct Cpu<'a, O>(&'a Cell<u64>, std::marker::PhantomData<O>);
    impl<O> Copy for Cpu<'_, O> {}
    impl<O> Clone for Cpu<'_, O> {
        fn clone(&self) -> Self {
            *self
        }
    }
    impl<O> std::ops::Deref for Cpu<'_, O> {
        type Target = metal::ComputeCommandEncoderRef;
        fn deref(&self) -> &Self::Target {
            unreachable!("CPU test reached Metal")
        }
    }
    impl<O: Observer> DispatchEncoder for Cpu<'_, O> {
        type Observation = O;
        fn launch_groups(self, grid: metal::MTLSize, threads: metal::MTLSize) {
            self.0.set(self.0.get() + grid.width * threads.width);
        }
    }

    fn exercise<O: Observer>() -> usize {
        let launched = Cell::new(0);
        let encoder = Cpu::<O>(&launched, std::marker::PhantomData);
        take_reads();
        for choice in [Choice::Qmv, Choice::Simd, Choice::Nax, Choice::Legacy7] {
            encoder.choice(choice);
            encoder.observe(|| trace_dispatch_path("cpu", 1, 64, 32));
            encoder.observe(|| {
                profile_dispatch_shape(DispatchProfileShape::matmul("cpu", 1, 32, 64, 0, 32))
            });
            super::dispatch_1d(encoder, 257);
            super::dispatch_groups(encoder, 3, 32);
        }
        assert_eq!(launched.get(), 4 * (512 + 96));
        take_reads()
    }

    assert_eq!(exercise::<()>(), 0);
    // Positive control detects broken instrumentation even with all flags unset.
    assert!(exercise::<Active>() >= 20);
}

#[cfg(feature = "devtools")]
#[test]
#[ignore = "Metal observer parity on synthetic Flash-Next weights"]
fn qwen4_observer_identity_synthetic() -> DiagResult {
    use super::speculative::{generate_ar, generate_speculative_streaming, SpecOptions};
    use crate::metal_backend::observer::take_reads;
    use crate::qwen_loader::qwen4_exp::{fixture::resident_fixture_with_head, Qwen4ExpCheckpoint};

    let dir = tempfile::tempdir()?;
    resident_fixture_with_head(dir.path(), false, 3, true)?;
    let open = |observe, mtp: bool| -> Result<_> {
        let mut ckpt = Qwen4ExpCheckpoint::open_full(dir.path())?;
        if !mtp {
            ckpt.config.mtp_layers = 0;
        }
        let mut session = FlashNextSession::open(ckpt, 32, None)?;
        assert!(!session.observe, "run without profiling or trace flags");
        session.observe = observe;
        Ok(session)
    };
    let run = |observe| -> Result<_> {
        let mut session = open(observe, false)?;
        session.prefill_with_rows(&(1..=20).collect::<Vec<_>>(), 4)?;
        take_reads();
        let mut output = Vec::new();
        // Serial first, then an ahead recording and its successor.
        let mut save = |step: super::session::StepOutput| {
            output.push(step.argmax);
            let token = step.argmax as usize;
            output.extend(step.logits.unwrap().into_iter().map(f32::to_bits));
            output.extend(step.layers.unwrap().into_iter().flatten().map(f32::to_bits));
            token
        };
        let next = save(session.step(21, true, true)?);
        crate::runtime_flags::with_qwen4_encode_ahead(true, || -> Result<()> {
            let mut steps = session.ar_steps(true, true, true);
            let next = save(steps.step(next, true)?);
            save(steps.step(next, false)?);
            Ok(())
        })?;
        assert_eq!(session.prepared_steps[0], 1);
        assert_eq!(take_reads() > 0, observe);
        Ok(output)
    };
    assert_eq!(run(false)?, run(true)?);

    // Force the AR continuation so the only D1 cycle accepts its draft
    // and appends the verified pair even when the natural draft misses.
    let prompt = [1, 2, 3, 4, 5];
    let reference = generate_ar(&mut open(false, false)?, &prompt, 3, &[])?;
    let force = |_, _, _, _| reference.tokens[1];
    let options = SpecOptions {
        overrides: Some(&force),
        ..SpecOptions::default()
    };
    let run_mtp = |observe| -> Result<_> {
        let mut session = open(observe, true)?;
        let mut first = true;
        let output =
            generate_speculative_streaming(&mut session, &prompt, 3, 1, &[], &options, |_, _| {
                // The first pending token separates prompt work from decode.
                if std::mem::take(&mut first) {
                    take_reads();
                }
                true
            })?;
        let reads = take_reads();
        assert_eq!(output.accepted, [1]);
        assert_eq!(session.mtp_rows(), Some(prompt.len() + 1));
        assert_eq!(reads > 0, observe, "D1 observation reads: {reads}");
        assert_eq!(output.tokens, reference.tokens);
        let bits: Vec<_> = output
            .residuals
            .into_iter()
            .flatten()
            .map(f32::to_bits)
            .collect();
        Ok((bits, session.mtp_state_digest()?))
    };
    crate::runtime_flags::with_qwen4_prefill_fast(false, || -> Result<()> {
        assert_eq!(run_mtp(false)?, run_mtp(true)?);
        Ok(())
    })?;
    Ok(())
}

#[test]
#[ignore = "Metal section counters on synthetic Flash-Next weights"]
fn qwen4_gpu_sections_identity_synthetic() -> DiagResult {
    gpu_sections::identity(
        module_path!(),
        "qwen4_gpu_sections_identity_synthetic",
        false,
        "1",
    )
}

#[test]
#[ignore = "Metal draft and verification counters on synthetic Flash-Next weights"]
fn qwen4_gpu_sections_mtp_identity_synthetic() -> DiagResult {
    gpu_sections::identity(
        module_path!(),
        "qwen4_gpu_sections_mtp_identity_synthetic",
        true,
        "1",
    )
}

#[test]
#[ignore = "Metal per-dispatch counters on synthetic Flash-Next weights"]
fn qwen4_gpu_sections_dispatch_identity_synthetic() -> DiagResult {
    gpu_sections::identity(
        module_path!(),
        "qwen4_gpu_sections_dispatch_identity_synthetic",
        false,
        "dispatch",
    )
}

#[test]
#[ignore = "Metal draft and verification per-dispatch counters on synthetic Flash-Next weights"]
fn qwen4_gpu_sections_dispatch_mtp_identity_synthetic() -> DiagResult {
    gpu_sections::identity(
        module_path!(),
        "qwen4_gpu_sections_dispatch_mtp_identity_synthetic",
        true,
        "dispatch",
    )
}

#[cfg(feature = "devtools")]
#[test]
#[ignore = "Metal command buffer timestamps on synthetic Flash-Next weights"]
fn qwen4_chrome_trace_synthetic() -> DiagResult {
    use crate::qwen_loader::qwen4_exp::{fixture::resident_fixture, Qwen4ExpCheckpoint};
    // Isolate the process-wide profile flags and writer from other tests.
    const CHILD: &str = "SARAGOSSA_TEST_CHROME_TRACE_CHILD";
    let dir = tempfile::tempdir()?;
    if std::env::var_os(CHILD).is_some() {
        resident_fixture(dir.path(), false, 3)?;
        if std::env::var_os(CHILD).as_deref() == Some(std::ffi::OsStr::new("legacy")) {
            use super::speculative::{generate_speculative, SpecOptions};
            crate::qwen_loader::qwen4_exp::add_mtp_fixture(dir.path())?;
            let mut session =
                FlashNextSession::open(Qwen4ExpCheckpoint::open(dir.path())?, 8, None)?;
            let run = generate_speculative(
                &mut session,
                &[1, 2, 3, 4],
                1,
                1,
                &[],
                &SpecOptions::default(),
            )?;
            assert_eq!(run.tokens.len(), 1);
            assert_eq!(session.position(), 4);
            return Ok(());
        }
        let mut session = FlashNextSession::open(Qwen4ExpCheckpoint::open(dir.path())?, 8, None)?;
        session.prefill_with_rows(&[1, 2, 3, 4], 2)?;
        session.step(5, false, false)?;
        return Ok(());
    }
    let path = dir.path().join("trace.json");
    let status = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--ignored",
            "--exact",
            "decode_resident::flash_next::tests::qwen4_chrome_trace_synthetic",
        ])
        .env(CHILD, "1")
        .env("SARAGOSSA_TRACE_CHROME", &path)
        .env("SARAGOSSA_RUST_DECODE_PROFILE", "1")
        .env("SARAGOSSA_QWEN4_PREFILL_PROFILE", "1")
        .env("SARAGOSSA_FLASH_NEXT_PROFILE", "0")
        .status()?;
    assert!(status.success());
    let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let events = trace["traceEvents"].as_array().ok_or("missing events")?;
    for (stage, count) in [("prefill chunk", 2), ("AR step", 1)] {
        let spans = || {
            events
                .iter()
                .filter(|e| e["ph"] == "X" && e["name"] == stage)
        };
        assert_eq!(
            spans()
                .filter(|e| e["pid"] == 2 && e["dur"].as_f64().is_some_and(|d| d > 0.0))
                .count(),
            count
        );
        for lane in ["encode", "staging", "submit", "wait"] {
            assert_eq!(
                spans()
                    .filter(|e| e["pid"] == 1 && e["cat"] == lane)
                    .count(),
                count
            );
        }
    }
    let path = dir.path().join("legacy.json");
    let status = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--ignored",
            "--exact",
            "decode_resident::flash_next::tests::qwen4_chrome_trace_synthetic",
        ])
        .env(CHILD, "legacy")
        .env("SARAGOSSA_TRACE_CHROME", &path)
        .env("SARAGOSSA_QWEN4_PREFILL_FAST", "0")
        .env("SARAGOSSA_RUST_DECODE_PROFILE", "0")
        .env("SARAGOSSA_QWEN4_PREFILL_PROFILE", "1")
        .env("SARAGOSSA_FLASH_NEXT_PROFILE", "0")
        .status()?;
    assert!(status.success());
    let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let events = trace["traceEvents"].as_array().ok_or("missing events")?;
    let snapshot = events
        .iter()
        .find(|e| e["name"] == "accelerations")
        .ok_or("missing snapshot")?;
    assert_eq!(snapshot["args"]["mtp_depth"]["value"], 1);
    assert!(snapshot["args"]["prompt_sha256"].is_string());
    for (stage, lane) in [
        ("prefill MTP verify", "wait"),
        ("prefill MTP commit", "accept"),
        ("prefill MTP replay", "wait"),
    ] {
        assert_eq!(
            events
                .iter()
                .filter(|e| e["ph"] == "X" && e["name"] == stage && e["cat"] == lane)
                .count(),
            3,
            "{stage}"
        );
    }
    assert!(!events
        .iter()
        .any(|e| e["name"] == "MTP verify" || e["name"] == "MTP commit"));
    Ok(())
}
