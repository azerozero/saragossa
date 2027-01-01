//! Exercise the full grouped encoder with known, deliberately skewed routes.
use super::*;
use crate::linear_attention::tests::DeterministicF32;
use crate::runtime_flags::{qwen4_moe_seg_variant, with_qwen4_moe_seg, MoeSegVariant};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

const E: usize = 256;
const H: usize = 2048;
const I: usize = 512;
const GUARD: u32 = 0x7fc0_dead;
const ROWS: [usize; 16] = [
    1023, 1024, 1151, 1152, 1153, 1535, 1536, 2047, 2048, 3071, 3072, 3839, 3840, 4095, 8192, 1153,
];
const COUNTS: [usize; 16] = [
    15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 1,
];
const GATES: [f32; 7] = [-32.0, -1.0, -1.0 / 8192.0, 0.0, 1.0 / 8192.0, 1.0, 32.0];
// buffer_from_slice copies bytes verbatim. Dense reads one f32 per column.
const SHARED_GATE: [f32; H] = {
    let mut gate = [0.0; H];
    gate[E] = 32.0;
    gate
};

// Reserve rank one for precise tail lengths. The two lowest surviving
// logits tie with each other and with a ninth, higher-index expert.
fn routes(t: usize) -> [usize; 8] {
    let mut ids = std::array::from_fn(|rank| 1 + (t * 97 + rank * 31) % 220);
    ids[0] = 0;
    let mut end = 0;
    for (i, count) in COUNTS.into_iter().enumerate() {
        end += count;
        if t < end {
            ids[1] = 240 + i;
            break;
        }
    }
    ids[6..].sort_unstable();
    ids
}

fn fixture_input(rng: &mut DeterministicF32, rows: usize) -> Vec<f32> {
    let mut input = rng.fill(rows * H, -1.0, 1.0);
    for (t, token) in input.chunks_exact_mut(H).enumerate() {
        token[..E].fill(0.0);
        token[E] = GATES[t % GATES.len()] / 32.0;
        token[239] = 1.25;
        for (rank, e) in routes(t).into_iter().enumerate() {
            token[e] = 2.0 - rank.min(6) as f32 * 0.125;
        }
    }
    input
}

#[test]
fn moe_seg_cpu_shared_gate_projects_each_logit() {
    let input = fixture_input(&mut DeterministicF32::new(0x35b8), GATES.len());
    for (token, expected) in input.chunks_exact(H).zip(GATES) {
        let logit: f32 = token.iter().zip(&SHARED_GATE).map(|(x, w)| x * w).sum();
        assert_eq!(logit, expected);
    }
}

#[test]
fn moe_seg_cpu_routes_cover_both_sides_of_each_tile() {
    for rows in ROWS {
        let mut histogram = [0; E];
        for t in 0..rows {
            let ids = routes(t);
            assert!(ids[6] < ids[7] && ids[7] < 239);
            for (i, &id) in ids.iter().enumerate() {
                assert!(!ids[..i].contains(&id));
                histogram[id] += 1;
            }
        }
        assert_eq!(histogram[0], rows);
        assert_eq!(&histogram[240..], &COUNTS);
        assert!(histogram[221..240].iter().all(|&n| n == 0));
    }
}

fn experts(ex: &MetalExecutor, n: usize, k: usize, seed: u32) -> Result<StackedAffineBuffers> {
    // NOTE: Keep every view distinct so offset swaps are observable.
    let start = match seed {
        5 => 16,
        11 => 64,
        _ => 112,
    };
    let [po, so, bo] = [start, start + 16, start + 32];
    let mut state = seed;
    let packed = (0..po / 4 + E * n * k / 8)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state ^ state.rotate_left(13)
        })
        .collect::<Vec<_>>();
    let mut rng = DeterministicF32::new(u64::from(seed));
    let mut scales = vec![0.0; so / 2];
    let mut biases = vec![0.0; bo / 2];
    let values = rng.fill(E * n * k / 64, 0.002, 0.004);
    biases.extend(values.iter().map(|s| -7.5 * s));
    scales.extend(values);
    Ok(StackedAffineBuffers {
        packed: ex.weight_buffer_from_u32(&packed)?,
        packed_offset: po as u64,
        scales: ex.weight_buffer_from_f32_as_bf16(&scales)?,
        scales_offset: so as u64,
        biases: ex.weight_buffer_from_f32_as_bf16(&biases)?,
        biases_offset: bo as u64,
        experts: E,
        out_dim: n,
        in_dim: k,
        packed_cols: k / 8,
        group_size: 64,
        bits: 4,
        groups: k / 64,
    })
}

pub(super) fn weights(ex: &MetalExecutor) -> Result<MetalMoeSharedWeights> {
    let dense = |out_dim, in_dim, values: &[f32]| -> Result<_> {
        Ok(MetalLinearWeightBuffers::Dense {
            rhs: ex.buffer_from_slice(values, "seg dense")?,
            rhs_bf16: None,
            out_dim,
            in_dim,
        })
    };
    let mut router = vec![0.0; E * H];
    for e in 0..E {
        router[e * H + e] = 1.0;
    }
    // Zero shared output keeps the error metric sensitive to routed values.
    let zeros = vec![0.0; 64 * H];
    Ok(MetalMoeSharedWeights {
        router: dense(E, H, &router)?,
        stacked: StackedMoeBuffers {
            gate: experts(ex, I, H, 5)?,
            up: experts(ex, I, H, 11)?,
            down: experts(ex, H, I, 19)?,
        },
        shared_gate: dense(1, H, &zeros[..H])?,
        shared_gate_proj: dense(64, H, &zeros)?,
        shared_up_proj: dense(64, H, &zeros)?,
        shared_down_proj: dense(H, 64, &zeros)?,
    })
}

pub(super) fn with_shared_u8(
    ex: &MetalExecutor,
    mut w: MetalMoeSharedWeights,
) -> Result<MetalMoeSharedWeights> {
    let mut rng = DeterministicF32::new(0x5128);
    let mut projection = |out_dim, in_dim, po: usize| -> Result<_> {
        let data = rng.fill(out_dim * in_dim, -0.02, 0.02);
        let dense = Tensor::from_vec(vec![out_dim, in_dim], data)?;
        let raw = AffineQuantizedTensor::quantize(&dense, 128, 8)?;
        let (so, bo) = (po + 16, po + 32);
        let mut packed = vec![GUARD; po / 4];
        packed.extend_from_slice(raw.packed_data());
        let mut scales = vec![0.0; so / 2];
        scales.extend_from_slice(&raw.scales_f32());
        let mut biases = vec![0.0; bo / 2];
        biases.extend_from_slice(&raw.biases_f32());
        Ok(MetalLinearWeightBuffers::AffineQuantized {
            packed: ex.weight_buffer_from_u32(&packed)?,
            packed_offset: po as u64,
            scales: ex.weight_buffer_from_f32_as_bf16(&scales)?,
            scales_offset: so as u64,
            biases: ex.weight_buffer_from_f32_as_bf16(&biases)?,
            biases_offset: bo as u64,
            out_dim,
            in_dim,
            packed_cols: in_dim / 4,
            group_size: 128,
            bits: 8,
            groups: in_dim / 128,
        })
    };
    w.shared_gate = MetalLinearWeightBuffers::Dense {
        rhs: ex.buffer_from_slice(&SHARED_GATE, "seg scalar gate")?,
        rhs_bf16: None,
        out_dim: 1,
        in_dim: H,
    };
    w.shared_gate_proj = projection(I, H, 160)?;
    w.shared_up_proj = projection(I, H, 208)?;
    w.shared_down_proj = projection(H, I, 256)?;
    Ok(w)
}

fn check_declines(ex: &MetalExecutor, weights: &StackedMoeBuffers, input: &BufferRef) {
    let eligible = |w: &StackedMoeBuffers, residual: Option<&BufferRef>| {
        ex.moe_segments(w, 2048, 8, true, residual).is_some()
    };
    assert!(eligible(weights, None));
    assert!(!eligible(weights, Some(input)));
    with_verify_strict_override(true, || {
        let _scope = install_verify_greedy_scope(true);
        assert!(!eligible(weights, None));
    });
    let mut bad = weights.clone();
    bad.gate.packed_offset = 4;
    assert!(!eligible(&bad, None));
    bad = weights.clone();
    bad.up.scales_offset = 1;
    assert!(!eligible(&bad, None));
    bad = weights.clone();
    bad.down.biases_offset = bad.down.biases.length();
    assert!(!eligible(&bad, None));
}

// Read the actual private grouping buffers before the next layer can reuse them.
fn check_segments(ex: &MetalExecutor, weights: &MetalMoeSharedWeights, rows: usize) -> Result<()> {
    let slots = rows * 8;
    let shape = ex.check_moe_shared_buffer_shapes(H, weights, 8)?;
    let scratch = ex.allocate_moe_shared_rows_scratch(rows, 8, &shape, None)?;
    let inverse = ex.private_u32_buffer(slots, "moe_seg_inverse")?;
    let map = ex.private_u32_buffer(slots, "moe_coop_perm")?;
    let mut staging = transfer::Staging::new(ex.device())?;
    let mut words = |buf: &BufferRef, len: usize| -> Result<Vec<u32>> {
        let mut bytes = vec![0; len * 4];
        transfer::read_bytes(&ex.queue, &mut staging, buf, 0, &mut bytes)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    };
    let ids = words(&scratch.indices, slots)?;
    let sorted = words(&map, slots)?;
    let inv = words(&inverse, slots)?;
    let mut by_row = vec![None; slots];
    for (t, token) in ids.chunks_exact(8).enumerate() {
        assert_eq!(token, routes(t).map(|id| id as u32), "token={t}");
        for (r, &e) in token.iter().enumerate() {
            let row = inv[8 * t + r] as usize;
            assert!(row < slots && by_row[row].replace(e).is_none());
            assert_eq!(sorted[row] as usize, t);
        }
    }
    assert!(by_row.iter().all(Option::is_some) && by_row.is_sorted());
    if matches!(
        weights.shared_down_proj,
        MetalLinearWeightBuffers::AffineQuantized { .. }
    ) {
        for (t, gate) in words(&scratch.shared_gate, rows)?.into_iter().enumerate() {
            assert_eq!(
                f32::from_bits(gate),
                GATES[t % GATES.len()],
                "shared gate rows={rows} token={t}"
            );
        }
        let sample = words(&scratch.shared_down, H * GATES.len())?;
        for token in sample.chunks_exact(H) {
            assert!(token.iter().all(|&v| f32::from_bits(v).is_finite()));
            assert!(token.iter().any(|&v| f32::from_bits(v) != 0.0));
        }
    }
    Ok(())
}

#[cfg(feature = "devtools")]
fn check_two_pass_bits(
    ex: &MetalExecutor,
    weights: &MetalMoeSharedWeights,
    rows: usize,
    actual: &[f32],
) -> Result<()> {
    let seg = ex
        .moe_segments(&weights.stacked, rows, 8, true, None)
        .expect("invariant: segmented encoder ran");
    let shape = ex.check_moe_shared_buffer_shapes(H, weights, 8)?;
    let scratch = ex.allocate_moe_shared_rows_scratch(rows, 8, &shape, None)?;
    let inverse = ex.private_u32_buffer(rows * 8, "moe_seg_inverse")?;
    // Reuse the very same sorted products and scores. A second histogram
    // could reserve rows in a different order and mask a combine error.
    let out = ex.buffer_from_slice(&vec![f32::from_bits(GUARD); actual.len() + 32], "two-pass")?;
    let cb = ex.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    assert!(!seg.combine(enc, &scratch.down, &inverse, &scratch.scores, &out, None));
    ex.encode_add_sigmoid_scaled_rows(
        enc,
        &scratch.shared_down,
        &scratch.shared_gate,
        &out,
        rows,
        H,
    )?;
    guard.end();
    commit_and_wait(cb)?;
    let expected = read_u32_buffer(&out, actual.len() + 32)?;
    assert!(expected[actual.len()..].iter().all(|&v| v == GUARD));
    for (i, (&x, &y)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(x.to_bits(), y, "two-pass mismatch rows={rows} element={i}");
    }
    Ok(())
}

fn run(
    ex: &MetalExecutor,
    weights: &MetalMoeSharedWeights,
    input: &BufferRef,
    rows: usize,
    seg: bool,
) -> Result<Vec<f32>> {
    let len = rows * H;
    let out = ex.buffer_from_slice(&vec![f32::from_bits(GUARD); len + 32], "seg output")?;
    let before = moe_seg_calls();
    let tiled = moe_coop_tiled_trace_for_test();
    let compact = seg && rows >= 1024;
    let fused = compact && qwen4_moe_seg_variant() == MoeSegVariant::Bm32;
    let paths = with_qwen4_moe_seg(seg, || {
        capture_dispatch_paths(|| {
            let mut keys = std::collections::HashSet::new();
            ex.shared_rows_coop_scratch_keys(weights, rows, 8, true, None, &mut keys);
            assert_eq!(keys.iter().any(|k| k.label == "moe_seg_inverse"), compact);
            assert_eq!(
                keys.iter().any(|k| k.label == "moe_coop_padded_offset"),
                !compact
            );
            if compact {
                let segments = ex
                    .moe_segments(&weights.stacked, rows, 8, true, None)
                    .expect("invariant: eligible compact shape");
                for (label, len) in [
                    ("moe_seg_inverse", rows * 8),
                    ("moe_coop_perm", rows * 8),
                    ("moe_coop_tile_expert", segments.descriptor_words()),
                ] {
                    assert!(keys.contains(&ScratchBufferKey::current(
                        label,
                        len,
                        MetalBufferElement::U32
                    )));
                }
            }
            let cb = ex.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            let guard = EncoderEndGuard::new(enc);
            let mut owned = Vec::new();
            ex.encode_moe_shared_rows_coop(
                enc, &mut owned, input, None, &out, rows, H, weights, 8, true, true, None, None,
                None,
            )?;
            guard.end();
            commit_and_wait(cb)
        })
    })?;
    let count = |prefix: &str| paths.iter().filter(|p| p.starts_with(prefix)).count();
    assert_eq!(
        moe_seg_calls() - before,
        usize::from(compact),
        "rows={rows}"
    );
    assert_eq!(
        moe_coop_tiled_trace_for_test() - tiled,
        usize::from(!compact)
    );
    assert_eq!(count("moe_seg_weighted_sum_shared "), usize::from(fused));
    assert_eq!(
        count("moe_seg_weighted_sum "),
        usize::from(compact && !fused)
    );
    assert_eq!(count("add_sigmoid_scaled_rows_f32 "), usize::from(!fused));
    if matches!(
        weights.shared_down_proj,
        MetalLinearWeightBuffers::AffineQuantized { .. }
    ) {
        assert_eq!(count("gemm_nax_u8_gs128_"), 3, "u8 fallback: {paths:?}");
    }
    let mut values = read_f32_buffer(&out, len + 32)?;
    assert!(values[len..].iter().all(|v| v.to_bits() == GUARD));
    values.truncate(len);
    assert!(values.iter().all(|v| v.is_finite()));
    Ok(values)
}

fn compare(rows: usize, reference: &[f32], actual: &[f32]) {
    let (mut l2, mut error, mut abs, mut max) = (0.0, 0.0, 0.0, 0.0_f64);
    let mut changed = 0;
    for (&x, &y) in reference.iter().zip(actual) {
        let delta = (f64::from(x) - f64::from(y)).abs();
        l2 += f64::from(x).powi(2);
        error += delta * delta;
        abs += delta;
        max = max.max(delta);
        changed += usize::from(x.to_bits() != y.to_bits());
    }
    let count = reference.len() as f64;
    let rms = (l2 / count).sqrt();
    let rel = (error / l2).sqrt();
    eprintln!(
        "moe_seg rows={rows} changed={changed}/{} ref_rms={rms:.7e} rel_l2={rel:.7e} mean_abs={:.7e} max_abs={max:.7e}",
        reference.len(), abs / count
    );
    // The compact path rounds SwiGLU intermediates and down products to bf16.
    assert!(rms > 0.0 && rel <= 0.01 && max <= 0.05 * rms, "rows={rows}");
}

#[test]
#[ignore = "synthetic Metal FAST router, shared SwiGLU and compact expert outputs"]
fn qwen4_no_cast_moe_bitwise() -> Result<()> {
    use crate::runtime_flags::{
        with_qwen4_prefill_fast, with_qwen4_prefill_no_cast, with_qwen4_u8_flags,
    };
    let ex = MetalExecutor::new_for_flash_next()?;
    if !ex.linear_nax_test_pipelines_available() {
        return Ok(());
    }
    let mut weights = with_shared_u8(&ex, weights(&ex)?)?;
    let rows = 1024;
    let mut rng = DeterministicF32::new(0x35b8_0016);
    let input = ex.buffer_from_slice(&fixture_input(&mut rng, rows), "input")?;
    let mirror = ex.buffer_from_slice(&vec![0_u16; rows * H], "input mirror")?;
    let mut values = rng.fill(E * H, -0.02, 0.02);
    for (i, bits) in [0x3f80_8000, 0x3f81_8000, 0xbf80_8000, 0xbf81_8000]
        .into_iter()
        .enumerate()
    {
        values[i] = f32::from_bits(bits);
    }
    let router = Linear::new(Tensor::from_vec(vec![E, H], values)?, None)?;
    weights.router = ex.resolve_linear_weight_buffers(router.weight(), "test router")?;
    weights.prepare_router_bf16(&ex, &router)?;
    let MetalLinearWeightBuffers::Dense {
        rhs,
        rhs_bf16: Some(packed),
        ..
    } = &weights.router
    else {
        return Err(InferError::Metal("missing router mirror".into()));
    };
    let expected = ex.buffer_from_slice(&vec![0_u16; E * H], "router reference")?;
    let cb = ex.queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    ex.encode_f32_to_bf16(guard.encoder(), rhs, &expected, E * H)?;
    ex.encode_f32_to_bf16(guard.encoder(), &input, &mirror, rows * H)?;
    guard.end();
    commit_and_wait(cb)?;
    assert_eq!(
        read_u16_buffer(packed, E * H)?,
        read_u16_buffer(&expected, E * H)?
    );
    let run = |direct| -> Result<_> {
        let out = ex.buffer_from_slice(&vec![f32::NAN; rows * H + 32], "output")?;
        let cb = ex.queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        let paths = with_qwen4_prefill_no_cast(direct, || {
            capture_dispatch_paths(|| {
                ex.encode_moe_shared_rows_coop(
                    guard.encoder(),
                    &mut Vec::new(),
                    &input,
                    None,
                    &out,
                    rows,
                    H,
                    &weights,
                    8,
                    true,
                    true,
                    direct.then_some(&mirror),
                    None,
                    None,
                )
            })
        })?;
        guard.end();
        commit_and_wait(cb)?;
        let count = |prefix: &str| paths.iter().filter(|p| p.starts_with(prefix)).count();
        assert_eq!(
            count("f32_to_bf16 "),
            if direct { 0 } else { 3 },
            "{paths:?}"
        );
        assert_eq!(count("swiglu_bf16 "), usize::from(direct));
        assert_eq!(count("moe_seg_gate_"), 1, "{paths:?}");
        let bits = read_u32_buffer(&out, rows * H + 32)?;
        assert!(bits[rows * H..].iter().all(|&b| b == f32::NAN.to_bits()));
        assert!(bits[..rows * H]
            .iter()
            .all(|&b| f32::from_bits(b).is_finite()));
        Ok(bits)
    };
    with_qwen4_prefill_fast(true, || {
        with_qwen4_u8_flags([true; 5], || {
            with_qwen4_moe_seg(true, || {
                with_fast_matmuls(true, || -> Result<()> {
                    let reference = run(false)?;
                    let direct = run(true)?;
                    for (i, (a, b)) in reference.iter().zip(&direct).enumerate() {
                        assert_eq!(a, b, "MoE output word {i}");
                    }
                    Ok(())
                })
            })
        })
    })
}

#[test]
#[ignore = "synthetic Metal: Qwen4 u4 segmented MoE requires MPP"]
fn qwen4_moe_seg_matches_grouped() -> TestResult {
    let grouped = moe_coop_tiled_trace_for_test();
    let segmented = moe_seg_calls();
    let mut comparisons = 0;
    run_fixtures(|ex, weights, input, rows| {
        if rows == 2048
            && matches!(
                weights.shared_down_proj,
                MetalLinearWeightBuffers::AffineQuantized { .. }
            )
        {
            check_declines(ex, &weights.stacked, input);
        }
        let reference = run(ex, weights, input, rows, false)?;
        let actual = run(ex, weights, input, rows, true)?;
        if rows < 1024 {
            assert!(reference
                .iter()
                .zip(&actual)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        } else {
            check_segments(ex, weights, rows)?;
        }
        compare(rows, &reference, &actual);
        comparisons += 1;
        Ok(())
    })?;
    assert_eq!(comparisons, ROWS.len() * 2);
    eprintln!(
        "moe_seg variant={:?} comparisons={comparisons} grouped={} segmented={}",
        qwen4_moe_seg_variant(),
        moe_coop_tiled_trace_for_test() - grouped,
        moe_seg_calls() - segmented
    );
    Ok(())
}

#[cfg(feature = "devtools")]
#[test]
#[ignore = "synthetic Metal: BM32 fused vs two-pass bits, requires MPP and the bm32 schedule"]
fn qwen4_moe_seg_dump_bits() -> TestResult {
    use std::io::Write;
    let mut dump = crate::runtime_flags::env_var_os_exact("SARAGOSSA_QWEN4_MOE_SEG_DUMP")
        .map(std::fs::File::create_new)
        .transpose()?;
    run_fixtures(|ex, weights, input, rows| {
        assert_eq!(
            qwen4_moe_seg_variant(),
            MoeSegVariant::Bm32,
            "set SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT=bm32"
        );
        let actual = run(ex, weights, input, rows, true)?;
        if rows >= 1024 {
            check_two_pass_bits(ex, weights, rows, &actual)?;
        }
        // Keep the original dump layout for comparisons across revisions.
        // The bitwise check needs MPP even when no dump file is requested.
        if let Some(file) = &mut dump {
            file.write_all(bytemuck::cast_slice(&actual))?;
        }
        Ok(())
    })?;
    if let Some(file) = dump {
        let bytes = ROWS.iter().sum::<usize>() * 2 * H * size_of::<f32>();
        assert_eq!(file.metadata()?.len(), bytes as u64, "incomplete BM32 dump");
    }
    Ok(())
}

fn run_fixtures(
    mut run_case: impl FnMut(&MetalExecutor, &MetalMoeSharedWeights, &BufferRef, usize) -> TestResult,
) -> TestResult {
    assert!(
        crate::runtime_flags::qwen4_prefill_moe_seg(),
        "set SARAGOSSA_QWEN4_PREFILL_MOE_SEG=1 with FAST enabled"
    );
    let ex = MetalExecutor::new_for_flash_next()?;
    assert!(
        ex.na_library_available_for_test(),
        "segmented MoE requires MPP"
    );
    let zero = weights(&ex)?;
    let shared = with_shared_u8(&ex, zero.clone())?;
    let mut rng = DeterministicF32::new(0x35b8);
    with_fast_matmuls(true, || {
        // Reuse the executor after the largest chunk with a short, ragged tail.
        for (index, rows) in ROWS.into_iter().enumerate() {
            let _capacity = scratch::enter_scratch_row_capacity(
                rows,
                if index + 1 == ROWS.len() { 8192 } else { rows },
            );
            let input = ex.buffer_from_slice(&fixture_input(&mut rng, rows), "seg input")?;
            for (fixture, weights) in [("zero", &zero), ("u8", &shared)] {
                run_case(&ex, weights, &input, rows)?;
                eprintln!(
                    "moe_seg_ok rows={rows} fixture={fixture} variant={:?} fused={}",
                    qwen4_moe_seg_variant(),
                    rows >= 1024 && qwen4_moe_seg_variant() == MoeSegVariant::Bm32
                );
            }
        }
        Ok(())
    })
}
