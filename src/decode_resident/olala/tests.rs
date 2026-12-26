//! Metal V and M layers against the f32 CPU reference (`src/olala_ref`).
//!
//! Tolerances pre-registered on 30 Nov 2026, before any comparison:
//! the GPU redoes the reference operations in the same order, except the
//! projections (f32 matmul with GPU reduction) and Metal `exp`/`tanh`/`sqrt`; these
//! few-ulp f32 gaps flip bf16 roundings of `q`/`k`/`v` and of the
//! attention output, a mechanism measured at milestone 1 between PyTorch and the
//! reference (V layers at 5.0e-4 at most, threshold 2e-3; chained guard 2.28e-2,
//! threshold 5e-2; KL 1.15e-5, threshold 1e-4). Same thresholds here:
//!
//! - CPU input of each V layer (teacher forcing): relative error of the
//!   layer output residual < 2e-3;
//! - hybrid chained pass (Metal V, CPU M and MoE) against the reference with
//!   exact states: KL < 1e-4 and identical argmax at each position, relative
//!   logits error < 5e-2; real: identical 8-token greedy.
//!
//! The synthetic model (`olala_mini`, window 8 < 20 tokens) crosses the sliding
//! window; the real one takes the `code` prompt (24 tokens), prefill 16.
//!
//! Measurements of 30 Nov 2026, thresholds met. Synthetic: residual <= 4.3e-8
//! (mixer <= 3.0e-7), logits 1.2e-7, KL 1.1e-15. Real: residual from 7.5e-5
//! (layer 34) to 8.8e-4 (layer 29, mixer 1.27e-3), logits 3.1e-3, max KL
//! 3.8e-5, identical argmax, identical 8-token greedy.
//!
//! M layers (Mamba-3 MIMO), tolerances pre-registered on 30 Nov 2026 before
//! any comparison, milestone 1 thresholds: the GPU redoes the reference
//! recurrence in the same order with exact f32 states; only the f32 matmuls
//! (`in_proj`, `mixer_proj`) and Metal `exp`/`log`/`tanh`/`cos`/`sin`
//! differ by a few ulp, with no bf16 rounding to flip. Milestone 1 threshold
//! for the M layers (PyTorch against reference, measured 1.7e-6):
//!
//! - CPU input of each M layer: relative residual error < 5e-6;
//! - hybrid chained pass (Metal V and M, CPU MoE): same thresholds as the
//!   V layers (KL < 1e-4, identical argmax, logits < 5e-2); real: identical
//!   8-token greedy.
//!
//! Measurements of 30 Nov 2026, thresholds met. Synthetic: M residual <= 1.6e-7
//! (mixer <= 4.5e-7), chained V+M logits 2.0e-7, KL 1.5e-15. Real: M residual
//! from 9.9e-8 (layer 7) to 2.76e-6 (layer 35, mixer 3.1e-6; mixer
//! at most 5.6e-6 at layer 23), chained V+M logits 3.9e-3, max KL 5.2e-5, identical
//! argmax, identical 8-token greedy.
//!
//! Full blocks (geodesics and latent relu² MoE on Metal), tolerances
//! pre-registered on 30 Nov 2026 before any comparison. The block tail
//! redoes the reference in the same f32 order; the router logit is a
//! sequential product identical to `linear`, so the top-k selection must
//! be the CPU's on an identical input. What remains is the `down_proj`,
//! `up_proj` and shared-expert matmuls (GPU reduction) and Metal `exp`/`sqrt`/`sin`/
//! `cos`, with no bf16 rounding: M-layer threshold.
//!
//! - block tail alone, CPU inputs `x` and `y`: relative residual error
//!   < 5e-6 and identical chosen experts at each token (a flip is
//!   diagnosed by its margin, never absorbed);
//! - full block (Metal mixer and block tail), CPU input: the mixer
//!   thresholds, V < 2e-3, M < 5e-6; routing flips printed;
//! - all-GPU chained pass (CPU embeddings and lm_head) against the reference with
//!   exact states: KL < 1e-4, identical argmax, logits < 5e-2; real:
//!   identical 8-token greedy.
//!
//! Measurements of 30 Nov 2026. First real pass, native Metal functions:
//! two flips in the block tail alone (layers 7 and 14, margins of one ulp,
//! 2.4e-7, one of them an exact tie on the CPU side) and all-GPU KL 6.8e-3 (pos 15,
//! flip at layer 24 with margin 3e-5 after an upstream drift of 1.3e-3): thresholds
//! not met. Diagnosis (`olala_router_bits_real`): router logits bit-exact;
//! geodesic different on 664 rows out of 864, σ on 27% of the experts
//! (<= 2 ulp). Fix: correctly rounded `sqrt`, divisions, `exp`, `sin`, `cos`;
//! the geodesic becomes bit-exact, the σ still differ
//! on 0.4% of the experts (<= 2 ulp) because the CPU libm `expf` is not
//! correctly rounded (one-ulp gap to the correct rounding verified in
//! extended precision), which stays out of reach. Thresholds met afterwards.
//! Synthetic: tail <= 1.6e-7, block <= 1.5e-7, all-GPU logits 2.2e-7, KL
//! 1.6e-15. Real: block tail <= 9.4e-7 with no flip (minimal CPU margin
//! zero: exact ties reproduced), M block <= 2.9e-6, V block <= 8.8e-4
//! (block flips only on exact CPU ties or one-ulp margins
//! after the V mixer), all-GPU logits 2.2e-3, max KL 1.3e-5, identical argmax,
//! identical 8-token greedy.

use super::block::BlockOutput;
use super::{OlalaAttnMetal, OlalaBlocksMetal, OlalaMambaMetal};
use crate::olala_ref::tests::{argmax, env_dir, kl, mini, Golden};
use crate::olala_ref::{OlalaCache, OlalaReference};
use crate::qwen4_exp::math::relative_error;
use crate::qwen_loader::olala::{OlalaCheckpoint, OlalaLayerKind};
use crate::{Result, Tensor};

/// Output residual of a V layer, CPU input.
const LAYER_TOL: f64 = 2.0e-3;
/// Output residual of an M layer, CPU input.
const MAMBA_LAYER_TOL: f64 = 5.0e-6;
/// Residual of the block tail alone (geodesics and MoE), CPU inputs.
const FINISH_TOL: f64 = 5.0e-6;
/// KL(reference‖hybrid) of the logits at each position.
const KL_TOL: f64 = 1.0e-4;
/// Relative error of the chained-pass logits.
const LOGITS_TOL: f64 = 5.0e-2;

/// Metal mixers: V layers, and M layers if loaded.
struct Gpu {
    v: OlalaAttnMetal,
    m: Option<OlalaMambaMetal>,
}

impl Gpu {
    fn new(reference: &OlalaReference, mamba: bool) -> Self {
        Self {
            v: OlalaAttnMetal::new(reference, 1, super::OlalaFast::EXACT)
                .expect("invariant: Metal V layers"),
            m: mamba.then(|| {
                OlalaMambaMetal::new(reference, 1, super::OlalaFast::EXACT)
                    .expect("invariant: Metal M layers")
            }),
        }
    }

    fn handles(&self, layer: usize) -> bool {
        self.v.is_attention(layer) || self.m.as_ref().is_some_and(|m| m.is_mamba(layer))
    }

    /// Metal output of the mixer of `layer`, CPU if the layer is not loaded.
    fn mixer(
        &mut self,
        layer: usize,
        x: &Tensor,
        cpu: &mut dyn FnMut() -> Result<Tensor>,
    ) -> Result<Tensor> {
        match &mut self.m {
            Some(m) if m.is_mamba(layer) => m.mixer(layer, x),
            _ if self.v.is_attention(layer) => self.v.mixer(layer, x),
            _ => cpu(),
        }
    }
}

/// Calls `forward_cached_with` in chunks: `split` then one token per
/// call; returns the final residual `[T, hidden]` flattened.
fn run(
    reference: &OlalaReference,
    ids: &[usize],
    split: usize,
    hook: &mut crate::olala_ref::MixerHook<'_>,
) -> Vec<f32> {
    let mut cache = OlalaCache::exact(&reference.checkpoint().config);
    let mut out = Vec::new();
    let mut start = 0;
    while start < ids.len() {
        let len = if start == 0 { split } else { 1 }.min(ids.len() - start);
        let hidden = reference
            .forward_cached_with(&mut cache, &ids[start..start + len], hook)
            .expect("invariant: cached forward");
        out.extend_from_slice(hidden.data());
        start += len;
    }
    out
}

fn logits(reference: &OlalaReference, hidden: &[f32]) -> Vec<f32> {
    let width = reference.checkpoint().config.hidden;
    let rows = Tensor::from_vec(vec![hidden.len() / width, width], hidden.to_vec())
        .expect("invariant: forme");
    reference
        .logits(&rows)
        .expect("invariant: logits")
        .into_data()
}

/// Worst relative error of the mixer and of the residual of each Metal layer,
/// CPU input.
fn teacher_forced(
    reference: &OlalaReference,
    ids: &[usize],
    split: usize,
    mamba: bool,
) -> Vec<(usize, f64, f64)> {
    let c = reference.checkpoint().config.clone();
    let mut gpu = Gpu::new(reference, mamba);
    let mut worst: Vec<(usize, f64, f64)> = Vec::new();
    run(reference, ids, split, &mut |layer, x, cpu| {
        let y = cpu()?;
        if gpu.handles(layer) {
            let y_gpu = gpu.mixer(layer, x, &mut || {
                Err(crate::InferError::Config("layer loaded".into()))
            })?;
            let (rel_y, _) = relative_error(y_gpu.data(), y.data());
            let want = reference.finish_layer(layer, x, &y)?.hidden;
            let got = reference.finish_layer(layer, x, &y_gpu)?.hidden;
            let (rel_h, _) = relative_error(got.data(), want.data());
            match worst.iter_mut().find(|w| w.0 == layer) {
                Some(w) => {
                    w.1 = w.1.max(rel_y);
                    w.2 = w.2.max(rel_h);
                }
                None => worst.push((layer, rel_y, rel_h)),
            }
        }
        Ok(y)
    });
    let expected = c
        .layer_kinds
        .iter()
        .filter(|k| mamba || **k == OlalaLayerKind::Attention)
        .count();
    assert_eq!(worst.len(), expected, "all Metal layers compared");
    worst
}

/// Hybrid final residual: layers loaded on Metal, the rest on CPU.
fn hybrid(reference: &OlalaReference, gpu: &mut Gpu, ids: &[usize], split: usize) -> Vec<f32> {
    run(reference, ids, split, &mut |layer, x, cpu| {
        gpu.mixer(layer, x, cpu)
    })
}

/// Compares the two passes and returns the failures (all measurements printed).
fn check(reference: &OlalaReference, ids: &[usize], split: usize, mamba: bool) -> Vec<String> {
    let c = &reference.checkpoint().config;
    let vocab = c.vocab;
    let mut failures = Vec::new();
    for (layer, rel_y, rel_h) in teacher_forced(reference, ids, split, mamba) {
        let (name, tol) = match c.layer_kinds[layer] {
            OlalaLayerKind::Attention => ("V", LAYER_TOL),
            OlalaLayerKind::Mamba => ("M", MAMBA_LAYER_TOL),
        };
        eprintln!("layer {name} {layer}: mixer rel={rel_y:.3e}, residual rel={rel_h:.3e}");
        if rel_h >= tol {
            failures.push(format!("layer {layer}: {rel_h:.3e}"));
        }
    }
    let want = logits(
        reference,
        &run(reference, ids, split, &mut |_, _, cpu| cpu()),
    );
    let mut gpu = Gpu::new(reference, mamba);
    let got = logits(reference, &hybrid(reference, &mut gpu, ids, split));
    let (rel, _) = relative_error(&got, &want);
    let mut worst_kl = 0.0_f64;
    let mut flips = Vec::new();
    for (pos, (a, b)) in want
        .chunks_exact(vocab)
        .zip(got.chunks_exact(vocab))
        .enumerate()
    {
        worst_kl = worst_kl.max(kl(a, b));
        if argmax(a) != argmax(b) {
            flips.push(pos);
        }
    }
    eprintln!("chained: logits rel={rel:.3e}, max KL={worst_kl:.3e}, argmax ≠ {flips:?}");
    if rel >= LOGITS_TOL || worst_kl >= KL_TOL || !flips.is_empty() {
        failures.push(format!(
            "chained: rel {rel:.3e}, KL {worst_kl:.3e}, {flips:?}"
        ));
    }
    failures
}

/// 8-token greedy, exact states on both sides; false if they diverge.
fn greedy_matches(reference: &OlalaReference, ids: &[usize], mamba: bool) -> bool {
    let steps = 8;
    let mut gpu = Gpu::new(reference, mamba);
    let c = reference.checkpoint().config.clone();
    let (mut cpu_cache, mut gpu_cache) = (OlalaCache::exact(&c), OlalaCache::exact(&c));
    let (mut cpu_in, mut gpu_in) = (ids.to_vec(), ids.to_vec());
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let last = |h: Tensor| logits(reference, h.last_row().expect("invariant: row"));
    for _ in 0..steps {
        let h = reference
            .forward_cached_with(&mut cpu_cache, &cpu_in, &mut |_, _, cpu| cpu())
            .expect("invariant: CPU");
        want.push(argmax(&last(h)));
        let h = reference
            .forward_cached_with(&mut gpu_cache, &gpu_in, &mut |layer, x, cpu| {
                gpu.mixer(layer, x, cpu)
            })
            .expect("invariant: hybrid");
        got.push(argmax(&last(h)));
        cpu_in = vec![want[want.len() - 1]];
        gpu_in = vec![got[got.len() - 1]];
    }
    eprintln!("greedy CPU {want:?}, hybrid {got:?}");
    got == want
}

fn real() -> (OlalaReference, Vec<usize>) {
    let reference = OlalaReference::new(
        OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR")).expect("invariant: weights"),
    );
    let ids = Golden::open(&env_dir("SARAGOSSA_OLALA_GOLDEN").join("code.safetensors")).ids("ids");
    (reference, ids)
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_v_layers_metal_match_cpu_reference_synthetic() {
    let (reference, golden) = mini();
    let ids = golden.ids("ids");
    assert!(
        reference.checkpoint().config.window < ids.len(),
        "window not crossed"
    );
    let failures = check(&reference, &ids, 5, false);
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GOLDEN"]
fn olala_v_layers_metal_match_cpu_reference_real() {
    let (reference, ids) = real();
    let mut failures = check(&reference, &ids, 16, false);
    if !greedy_matches(&reference, &ids, false) {
        failures.push("greedy".into());
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_m_layers_metal_match_cpu_reference_synthetic() {
    let (reference, golden) = mini();
    let ids = golden.ids("ids");
    let failures = check(&reference, &ids, 5, true);
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GOLDEN"]
fn olala_m_layers_metal_match_cpu_reference_real() {
    let (reference, ids) = real();
    let mut failures = check(&reference, &ids, 16, true);
    if !greedy_matches(&reference, &ids, true) {
        failures.push("greedy".into());
    }
    assert!(failures.is_empty(), "{failures:?}");
}

fn row(x: &Tensor, t: usize) -> Tensor {
    let width = x.as_matrix().expect("invariant: matrix").1;
    Tensor::from_vec(
        vec![1, width],
        x.data()[t * width..(t + 1) * width].to_vec(),
    )
    .expect("invariant: row")
}

/// Worst gaps of a layer with CPU input.
#[derive(Default)]
struct BlockStats {
    finish_rel: f64,
    block_rel: f64,
    /// `(position, CPU margin, GPU margin)` of the tokens with different experts.
    finish_flips: Vec<(usize, f32, f32)>,
    block_flips: Vec<(usize, f32, f32)>,
    min_margin: f32,
    seen: usize,
}

fn route_flips(
    reference: &OlalaReference,
    layer: usize,
    (x, y): (&Tensor, &Tensor),
    want: &[Vec<usize>],
    got: &BlockOutput,
    base: usize,
) -> Result<Vec<(usize, f32, f32)>> {
    let mut out = Vec::new();
    for (t, (w, g)) in want.iter().zip(&got.routes).enumerate() {
        if w != g {
            let cpu = reference.finish_layer(layer, &row(x, t), &row(y, t))?;
            eprintln!("layer {layer} pos {}: CPU {w:?}, GPU {g:?}", base + t);
            out.push((base + t, cpu.route_margin, got.margins[t]));
        }
    }
    Ok(out)
}

/// Block tail alone and full Metal block, CPU input of each layer.
fn block_teacher_forced(
    reference: &OlalaReference,
    ids: &[usize],
    split: usize,
) -> Vec<BlockStats> {
    let layers = reference.checkpoint().config.layer_kinds.len();
    let mut gpu = OlalaBlocksMetal::new(reference, 1, super::OlalaFast::EXACT)
        .expect("invariant: blocs Metal");
    let mut stats: Vec<BlockStats> = (0..layers)
        .map(|_| BlockStats {
            min_margin: f32::INFINITY,
            ..BlockStats::default()
        })
        .collect();
    run(reference, ids, split, &mut |layer, x, cpu| {
        let y = cpu()?;
        let want = reference.finish_layer(layer, x, &y)?;
        let fin = gpu.finish(layer, x, &y)?;
        let blk = gpu.block(layer, x)?;
        let st = &mut stats[layer];
        st.finish_rel = st
            .finish_rel
            .max(relative_error(fin.hidden.data(), want.hidden.data()).0);
        st.block_rel = st
            .block_rel
            .max(relative_error(blk.hidden.data(), want.hidden.data()).0);
        st.min_margin = st.min_margin.min(want.route_margin);
        let base = st.seen;
        st.finish_flips.extend(route_flips(
            reference,
            layer,
            (x, &y),
            &want.routes,
            &fin,
            base,
        )?);
        st.block_flips.extend(route_flips(
            reference,
            layer,
            (x, &y),
            &want.routes,
            &blk,
            base,
        )?);
        st.seen += x.as_matrix()?.0;
        Ok(y)
    });
    stats
}

/// Compare both tails on the same CPU mixer outputs. A changed route is
/// a failure even if its contribution is too small to move the residual.
#[test]
#[ignore = "Metal GPU, synthetic Olala block tails"]
fn olala_moe_decode_oracle_synthetic() -> Result<()> {
    use super::OlalaFast;
    let (reference, golden) = mini();
    let ids = golden.ids("ids");
    let mut current = OlalaBlocksMetal::new(&reference, 1, OlalaFast::V4_X)?;
    let mut fused = OlalaBlocksMetal::new(&reference, 1, OlalaFast::XP)?;
    let mut max_current = 0.0_f64;
    let mut max_cpu = 0.0_f64;
    let mut rows = 0;
    run(&reference, &ids, 1, &mut |layer, x, cpu| {
        let y = cpu()?;
        let want = reference.finish_layer(layer, x, &y)?;
        let old = current.finish(layer, x, &y)?;
        assert!(fused.moe.fused_steps(super::Pass::Decode, layer).is_some());
        let got = fused.finish(layer, x, &y)?;
        let a = relative_error(got.hidden.data(), old.hidden.data()).0;
        let b = relative_error(got.hidden.data(), want.hidden.data()).0;
        assert!(
            a < FINISH_TOL && b < FINISH_TOL,
            "row {rows} layer {layer}: relative L2 current={a:.3e}, CPU={b:.3e}"
        );
        assert_eq!(
            got.routes, old.routes,
            "row {rows} layer {layer}, margin {:?}",
            old.margins
        );
        assert_eq!(
            got.routes, want.routes,
            "row {rows} layer {layer}, CPU margin {}",
            want.route_margin
        );
        assert_eq!(got.margins, old.margins);
        assert_eq!(fused.router_trace()?, current.router_trace()?);
        max_current = max_current.max(a);
        max_cpu = max_cpu.max(b);
        rows += 1;
        Ok(y)
    });
    assert_eq!(
        rows,
        ids.len() * reference.checkpoint().config.layer_kinds.len()
    );
    eprintln!("MoE decode: {rows} identical routes, max relative L2 current={max_current:.3e}, CPU={max_cpu:.3e}");
    Ok(())
}

/// Logits of all positions, all-GPU.
fn gpu_logits(reference: &OlalaReference, ids: &[usize]) -> Vec<f32> {
    let mut gpu = OlalaBlocksMetal::new(reference, 1, super::OlalaFast::EXACT)
        .expect("invariant: blocs Metal");
    let hidden = gpu
        .forward(&reference.embed(ids).expect("invariant: embed"))
        .expect("invariant: forward Metal");
    logits(reference, hidden.data())
}

/// Compares blocks and the all-GPU chained pass; returns the failures.
fn check_blocks(reference: &OlalaReference, ids: &[usize], split: usize) -> Vec<String> {
    let c = &reference.checkpoint().config;
    let mut failures = Vec::new();
    for (layer, st) in block_teacher_forced(reference, ids, split)
        .iter()
        .enumerate()
    {
        let (name, tol) = match c.layer_kinds[layer] {
            OlalaLayerKind::Attention => ("V", LAYER_TOL),
            OlalaLayerKind::Mamba => ("M", MAMBA_LAYER_TOL),
        };
        eprintln!(
            "block {name} {layer}: tail rel={:.3e}, block rel={:.3e}, min margin={:.3e}, \
             tail flips {:?}, block flips {:?}",
            st.finish_rel, st.block_rel, st.min_margin, st.finish_flips, st.block_flips
        );
        if st.finish_rel >= FINISH_TOL || !st.finish_flips.is_empty() {
            failures.push(format!("block tail {layer}: {:.3e}", st.finish_rel));
        }
        if st.block_rel >= tol {
            failures.push(format!("block {layer}: {:.3e}", st.block_rel));
        }
    }
    let want = logits(
        reference,
        &run(reference, ids, split, &mut |_, _, cpu| cpu()),
    );
    let got = gpu_logits(reference, ids);
    let (rel, _) = relative_error(&got, &want);
    let mut worst_kl = 0.0_f64;
    let mut flips = Vec::new();
    for (pos, (a, b)) in want
        .chunks_exact(c.vocab)
        .zip(got.chunks_exact(c.vocab))
        .enumerate()
    {
        worst_kl = worst_kl.max(kl(a, b));
        if argmax(a) != argmax(b) {
            flips.push(pos);
        }
    }
    eprintln!("all-GPU: logits rel={rel:.3e}, max KL={worst_kl:.3e}, argmax ≠ {flips:?}");
    if rel >= LOGITS_TOL || worst_kl >= KL_TOL || !flips.is_empty() {
        failures.push(format!(
            "all-GPU: rel {rel:.3e}, KL {worst_kl:.3e}, {flips:?}"
        ));
    }
    failures
}

/// 8-token all-GPU greedy against the exact-state reference.
fn greedy_gpu_matches(reference: &OlalaReference, ids: &[usize]) -> bool {
    let steps = 8;
    let mut gpu = OlalaBlocksMetal::new(reference, 1, super::OlalaFast::EXACT)
        .expect("invariant: blocs Metal");
    let mut cache = OlalaCache::exact(&reference.checkpoint().config);
    let (mut cpu_in, mut gpu_in) = (ids.to_vec(), ids.to_vec());
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let last = |h: Tensor| logits(reference, h.last_row().expect("invariant: row"));
    for _ in 0..steps {
        let h = reference
            .forward_cached(&mut cache, &cpu_in)
            .expect("invariant: CPU");
        want.push(argmax(&last(h)));
        let h = gpu
            .forward(&reference.embed(&gpu_in).expect("invariant: embed"))
            .expect("invariant: Metal");
        got.push(argmax(&last(h)));
        cpu_in = vec![want[want.len() - 1]];
        gpu_in = vec![got[got.len() - 1]];
    }
    eprintln!("CPU greedy {want:?}, all-GPU {got:?}");
    got == want
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_blocks_metal_match_cpu_reference_synthetic() {
    let (reference, golden) = mini();
    let failures = check_blocks(&reference, &golden.ids("ids"), 5);
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GOLDEN"]
fn olala_blocks_metal_match_cpu_reference_real() {
    let (reference, ids) = real();
    let mut failures = check_blocks(&reference, &ids, 16);
    if !greedy_gpu_matches(&reference, &ids) {
        failures.push("greedy".into());
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// Diagnostic without threshold: bit-exactness of the router input
/// (geodesic), of its logits (sequential product on the GPU input) and of the σ
/// (Metal `exp` on the GPU logits), block tail alone with CPU input.
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GOLDEN"]
fn olala_router_bits_real() {
    let (reference, ids) = real();
    let ckpt = reference.checkpoint();
    let mut gpu = OlalaBlocksMetal::new(&reference, 1, super::OlalaFast::EXACT)
        .expect("invariant: blocs Metal");
    // (values compared, geodesic ≠, logits ≠, σ ≠, worst σ gap in ulp)
    let mut counts = (0_usize, 0_usize, 0_usize, 0_usize, 0_u32);
    run(&reference, &ids, 16, &mut |layer, x, mixer| {
        let y = mixer()?;
        let l = format!("model.layers.{layer}.");
        let s = |n: &str| ckpt.scalar(&format!("{l}{n}"));
        let gate = ckpt.matrix(&format!("{l}mlp.moe_gate.weight"))?;
        for t in 0..x.as_matrix()?.0 {
            let (xr, yr) = (row(x, t), row(&y, t));
            gpu.finish(layer, &xr, &yr)?;
            let (mid, logit, sigma) = gpu.router_trace()?;
            let want = crate::olala_ref::geodesic(
                &xr,
                &yr,
                s("geodesic_mixer.scale")?,
                s("geodesic_mixer.bias")?,
                layer,
            )?;
            let cpu_logit =
                Tensor::from_vec(vec![1, mid.len()], mid.clone())?.matmul_rhs_t(&gate)?;
            counts.0 += 1;
            counts.1 += usize::from(
                mid.iter()
                    .zip(want.data())
                    .any(|(a, b)| a.to_bits() != b.to_bits()),
            );
            counts.2 += usize::from(
                logit
                    .iter()
                    .zip(cpu_logit.data())
                    .any(|(a, b)| a.to_bits() != b.to_bits()),
            );
            for (l, s) in logit.iter().zip(&sigma) {
                let cpu = crate::qwen4_exp::math::sigmoid(*l);
                let ulp = cpu.to_bits().abs_diff(s.to_bits());
                if ulp != 0 && counts.3 < 8 {
                    let e = f64::from(-*l).exp();
                    eprintln!(
                        "σ({l:e}): CPU {cpu:e}, GPU {s:e}, f64 {:e}; exp CPU {:e}, f64 {e:e}",
                        1.0 / (1.0 + e),
                        (-*l).exp()
                    );
                }
                counts.3 += usize::from(ulp != 0);
                counts.4 = counts.4.max(ulp);
            }
        }
        Ok(y)
    });
    eprintln!(
        "router: {} tokens×layers, geodesic ≠ {}, logits ≠ {}, σ ≠ {} (max {} ulp)",
        counts.0, counts.1, counts.2, counts.3, counts.4
    );
}

/// Diagnostic without threshold: along the all-GPU pass, drift of the input
/// of each layer and routing flips (CPU and GPU margins of the token);
/// per-position KL of the all-GPU pass and of the hybrid (CPU MoE).
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GOLDEN"]
fn olala_blocks_metal_chain_routes_real() {
    let (reference, ids) = real();
    let c = reference.checkpoint().config.clone();
    let mut cpu: Vec<Vec<(Tensor, Vec<usize>, f32)>> = vec![Vec::new(); c.layer_kinds.len()];
    let want_hidden = run(&reference, &ids, 16, &mut |layer, x, mixer| {
        let y = mixer()?;
        for t in 0..x.as_matrix()?.0 {
            let out = reference.finish_layer(layer, &row(x, t), &row(&y, t))?;
            cpu[layer].push((row(x, t), out.routes[0].clone(), out.route_margin));
        }
        Ok(y)
    });
    let want = logits(&reference, &want_hidden);
    let mut gpu = OlalaBlocksMetal::new(&reference, 1, super::OlalaFast::EXACT)
        .expect("invariant: blocs Metal");
    let embed = reference.embed(&ids).expect("invariant: embed");
    let mut got_hidden = Vec::new();
    for t in 0..ids.len() {
        let mut h = row(&embed, t);
        for (layer, states) in cpu.iter().enumerate() {
            let (x_cpu, r_cpu, m_cpu) = &states[t];
            let (rel, _) = relative_error(h.data(), x_cpu.data());
            let out = gpu.block(layer, &h).expect("invariant: Metal block");
            if out.routes[0] != *r_cpu {
                eprintln!(
                    "pos {t} layer {layer}: input rel {rel:.3e}, CPU margin {m_cpu:.3e}, \
                     GPU {:.3e}, CPU {r_cpu:?}, GPU {:?}",
                    out.margins[0], out.routes[0]
                );
            }
            h = out.hidden;
        }
        got_hidden.extend_from_slice(h.data());
    }
    let got = logits(&reference, &got_hidden);
    let mut hybrid_gpu = Gpu::new(&reference, true);
    let mixed = logits(&reference, &hybrid(&reference, &mut hybrid_gpu, &ids, 16));
    for (pos, ((a, b), m)) in want
        .chunks_exact(c.vocab)
        .zip(got.chunks_exact(c.vocab))
        .zip(mixed.chunks_exact(c.vocab))
        .enumerate()
    {
        eprintln!(
            "pos {pos}: all-GPU KL {:.3e}, hybrid {:.3e}",
            kl(a, b),
            kl(a, m)
        );
    }
}

// Mini's widest projection has K=128. Cross two 512-column blocks here
// so the fast f32 selector would actually change the dispatch.
fn check_aligned_f32_fallback(executor: &crate::metal_backend::MetalExecutor) -> Result<()> {
    use super::{upload, weights, OlalaFast, Projections, TiledPrecision};
    use crate::metal_backend::{
        capture_dispatch_paths, commit_and_wait, ops::shadow, EncoderEndGuard,
    };
    use crate::olala_ref::tests::gemm::{rhs, samples};
    use crate::runtime_flags::{with_shared_ops, SharedOps};

    let (n, k) = (64, 1024);
    let queue = executor.device().new_command_queue();
    let input = upload(executor, &samples(32 * k, 17));
    let weight = weights(executor, n, k, &rhs(n * k, 37), false, None)?;
    for (rows, linear) in [
        (32, None),
        (32, Some(TiledPrecision::Precise)),
        (31, Some(TiledPrecision::Fast)),
        (1, Some(TiledPrecision::Fast)),
    ] {
        let mode = OlalaFast {
            linear,
            ..OlalaFast::EXACT
        }
        .projection_mode();
        let run = |ops| {
            with_shared_ops(ops, || {
                shadow::capture(|| {
                    let out = upload(executor, &vec![f32::NAN; rows * n]);
                    let cb = queue.new_command_buffer();
                    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
                    let plan = Projections::new(executor, rows, 32, mode)?;
                    let paths = capture_dispatch_paths(|| {
                        plan.encode(guard.encoder(), &input, k, &weight, &out)
                    })?;
                    guard.end();
                    commit_and_wait(cb)?;
                    Ok(paths)
                })
            })
        };
        let old = run(SharedOps::default())?;
        let new = run(SharedOps {
            linear: true,
            ..SharedOps::default()
        })?;
        assert!(old.visited.is_empty() && new.visited.contains("linear"));
        assert_eq!(
            old.output,
            [format!("dense_matmul_rhs_t_f32 M={rows} N={n} K={k}")]
        );
        assert_eq!(old.output, new.output);
        assert_eq!(old.words.len(), 1);
        let (_, bits) = &old.words[0];
        assert_eq!(bits.len(), rows * n);
        assert!(bits.iter().all(|&v| f32::from_bits(v).is_finite()));
        assert_eq!(old.words, new.words);
    }
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic shared projections and rejected spans"]
fn olala_ops_linear_synthetic() -> crate::Result<()> {
    use super::{upload, weights, ProjectionMode, Projections, TiledPrecision};
    use crate::metal_backend::{commit_and_wait, read_f32_buffer, EncoderEndGuard, MetalExecutor};
    use crate::runtime_flags::{with_shared_ops, SharedOps};

    let ops = SharedOps {
        linear: true,
        ..SharedOps::default()
    };
    with_shared_ops(ops, || {
        olala_linear_precision_synthetic()?;
        super::quant_tests::check_ragged_tiles()?;

        let executor = MetalExecutor::new()?;
        check_aligned_f32_fallback(&executor)?;
        let queue = executor.device().new_command_queue();
        let short = upload(&executor, &[1.0_f32; 63]);
        let weight = weights(&executor, 64, 64, &[1.0; 4096], true, None)?;
        let out = upload(&executor, &[-1.0_f32; 32 * 64]);
        let before = executor.linear_by_quant_shape_lhs_conversions();
        let cb = queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        let mode = ProjectionMode {
            nax: Some(TiledPrecision::Fast),
            continuous_f32: false,
        };
        for rows in [1, 31, 32] {
            let plan = Projections::new(&executor, rows, 33, mode)?;
            assert!(plan
                .encode(guard.encoder(), &short, 64, &weight, &out)
                .is_err());
        }
        guard.end();
        commit_and_wait(cb)?;
        assert_eq!(executor.linear_by_quant_shape_lhs_conversions(), before);
        assert!(read_f32_buffer(&out, 32 * 64)?.iter().all(|&x| x == -1.0));
        Ok(())
    })
}

#[test]
fn olala_exact_projection_selection() {
    use super::{OlalaFast as Fast, ProjectionMode, TiledPrecision};

    let resolve = |exact, list| {
        Fast::DEFAULT
            .resolve(exact, list, Fast::EXACT)
            .projection_mode()
    };
    let continuous = ProjectionMode {
        nax: None,
        continuous_f32: true,
    };
    assert_eq!(resolve(true, Some("linear,reorg")), continuous);
    assert_eq!(Fast::EXACT.projection_mode(), continuous);
    for list in ["", "reorg", "grouped_experts"] {
        assert_eq!(resolve(false, Some(list)), continuous, "{list}");
    }
    let qmv = ProjectionMode {
        nax: None,
        continuous_f32: false,
    };
    for list in ["weights", "weights,reorg"] {
        assert_eq!(resolve(false, Some(list)), qmv, "{list}");
    }
    let nax = Some(TiledPrecision::Precise);
    assert_eq!(
        resolve(false, Some("linear,reorg")),
        ProjectionMode { nax, ..continuous }
    );
    for fast in [Fast::DEFAULT, Fast::XP] {
        assert_eq!(fast.projection_mode(), ProjectionMode { nax, ..qmv });
    }
}

#[test]
#[ignore = "Metal GPU, synthetic bf16 weights with NAX or QMV fallback"]
fn olala_linear_precision_synthetic() -> crate::Result<()> {
    use super::{upload, weights, ProjectionMode, Projections, TiledPrecision};
    use crate::metal_backend::{commit_and_wait, read_f32_buffer, EncoderEndGuard, MetalExecutor};
    use crate::olala_ref::tests::gemm::{relative_l2, rhs, samples};

    let executor = MetalExecutor::new()?;
    let queue = executor.device().new_command_queue();
    let nax = executor.linear_nax_test_pipelines_available();
    let (rows, k) = (65, 384);
    let x = samples(rows * k, 17);
    let input = upload(&executor, &x);
    for n in [64, 68] {
        let w = rhs(n * k, 37);
        let weight = weights(&executor, n, k, &w, true, None)?;
        let run = |precision: Option<TiledPrecision>| -> crate::Result<_> {
            let out = upload(&executor, &vec![-99.0_f32; 128 * n]);
            let before = executor.linear_by_quant_shape_dispatches();
            let split = executor.linear_precise_dispatches();
            let casts = executor.linear_by_quant_shape_lhs_conversions();
            let cb = queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            let mode = ProjectionMode {
                nax: precision,
                continuous_f32: false,
            };
            Projections::new(&executor, rows, 128, mode)?.encode(
                guard.encoder(),
                &input,
                k,
                &weight,
                &out,
            )?;
            guard.end();
            commit_and_wait(cb)?;
            assert_eq!(
                executor.linear_by_quant_shape_dispatches() - before,
                usize::from(nax && precision.is_some())
            );
            assert_eq!(
                executor.linear_precise_dispatches() - split,
                usize::from(nax && precision == Some(TiledPrecision::Precise))
            );
            assert_eq!(
                executor.linear_by_quant_shape_lhs_conversions() - casts,
                usize::from(nax && precision == Some(TiledPrecision::Fast))
            );
            let mut got = read_f32_buffer(&out, 128 * n)?;
            assert!(got[rows * n..].iter().all(|&v| v == -99.0));
            got.truncate(rows * n);
            Ok(got)
        };
        let want = run(None)?;
        let fast = relative_l2(&run(Some(TiledPrecision::Fast))?, &want);
        let split = relative_l2(&run(Some(TiledPrecision::Precise))?, &want);
        eprintln!("linear N={n} relative L2 vs exact: fast={fast:.3e}, precise={split:.3e}");
        if !nax {
            assert_eq!((fast, split), (0.0, 0.0), "N={n}, QMV fallback");
            continue;
        }
        assert!(fast < 0.005, "N={n}, fast={fast:.3e}");
        assert!(split < 3e-5, "N={n}, split={split:.3e}");
        assert!(
            split < fast / 50.0,
            "N={n}, split={split:.3e}, fast={fast:.3e}"
        );
    }
    Ok(())
}
