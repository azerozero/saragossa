//! Ignored oracles of the official MoE MTP head of the 35B-A3B (gates G0-G2).
//!
//! Variables: `SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL` (35B trunk),
//! `SARAGOSSA_RUST_MTP_SIDECAR` (official head) and, for the agreement
//! measurements, `SARAGOSSA_RUST_MTP_ORACLE_PROMPTS` (JSON `{id: prompt}`).

use super::mtp::{MtpLoadContext, MtpMoeQuant};
use super::*;
use crate::oracle::cosine;
use safetensors::SafeTensors;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Draft agreement prompts: ≥ 1024 generated positions (Fable 4).
const AGREEMENT_PROMPTS: [&str; 3] = ["T1", "T2", "T7"];
const AGREEMENT_NEW_TOKENS: usize = 400;

fn model_dir() -> Option<PathBuf> {
    let dir = crate::runtime_flags::env_var_os("SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL")
        .map(PathBuf::from)
        .filter(|path| path.is_dir());
    crate::test_support::require_real_model(
        dir,
        "SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL pointing to the 35B-A3B",
    )
}

fn sidecar_path(assets: &crate::ModelAssets) -> Result<PathBuf> {
    // The local trunk can bundle a different head from the G0-G2 fixture.
    let requested = crate::runtime_flags::env_var_os_exact("SARAGOSSA_RUST_MTP_SIDECAR");
    explicit_sidecar(requested.map(PathBuf::from), assets.mtp.path.as_deref())
}

fn explicit_sidecar(requested: Option<PathBuf>, loaded: Option<&Path>) -> Result<PathBuf> {
    requested
        .filter(|path| !path.as_os_str().is_empty() && Some(path.as_path()) == loaded)
        .ok_or_else(|| {
            InferError::Config(
                "set SARAGOSSA_RUST_MTP_SIDECAR explicitly to the official head used by the oracle"
                    .into(),
            )
        })
}

#[test]
fn moe_oracle_requires_explicit_sidecar_without_device() -> Result<()> {
    let head = Path::new("official/mtp.safetensors");
    assert!(explicit_sidecar(None, Some(head)).is_err());
    assert!(explicit_sidecar(Some(PathBuf::new()), Some(Path::new(""))).is_err());
    assert!(explicit_sidecar(Some(head.into()), Some(Path::new("mtp.safetensors"))).is_err());
    assert_eq!(explicit_sidecar(Some(head.into()), Some(head))?, head);
    Ok(())
}

fn rms(values: &[f32]) -> f32 {
    let sum = values
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>();
    (sum / values.len().max(1) as f64).sqrt() as f32
}

fn median(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f32::NAN)
}

fn dense_of(weight: &LinearWeight) -> Result<Tensor> {
    match weight {
        LinearWeight::Dense(tensor) => Ok(tensor.clone()),
        LinearWeight::DenseBf16(tensor) => tensor.to_tensor(),
        LinearWeight::DenseShared(tensor) => tensor.to_tensor(),
        LinearWeight::AffineQuantized(tensor) => tensor.dequantize(),
        LinearWeight::MicroScaled(tensor) => tensor.dequantize(),
    }
}

/// Relative affine gs64 quantization error `‖W − Ŵ‖ / ‖W‖`.
fn quant_error(weight: &Tensor, bits: usize) -> Result<f32> {
    let restored = crate::AffineQuantizedTensor::quantize(weight, 64, bits)?.dequantize()?;
    let diff = weight
        .data()
        .iter()
        .zip(restored.data())
        .map(|(a, b)| a - b)
        .collect::<Vec<_>>();
    Ok(rms(&diff) / rms(weight.data()).max(f32::MIN_POSITIVE))
}

/// G0 (format and numerics): finite tensors, RMS within a ratio [¼, 4] of
/// trunk full-attn MoE layer 39 (excluding `fc`, which has no counterpart), bounded
/// quantization error (u4 < 0.15, u8 < 0.02 relative). Norms reported
/// after `1 + weight`.
#[test]
#[ignore = "requires the 35B-A3B and SARAGOSSA_RUST_MTP_SIDECAR"]
fn mtp_moe_head_weights_are_plausible() -> Result<()> {
    let Some(dir) = model_dir() else {
        return Ok(());
    };
    let assets = crate::ModelAssets::load_local(&dir)?;
    let bytes = std::fs::read(sidecar_path(&assets)?)
        .map_err(|source| InferError::Config(format!("sidecar read: {source}")))?;
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|source| InferError::Config(format!("parse sidecar: {source}")))?;
    let tensor = |name: &str| -> Result<Tensor> {
        let view = st
            .tensor(name)
            .map_err(|source| InferError::Config(format!("{name}: {source}")))?;
        Tensor::from_vec(
            view.shape().to_vec(),
            crate::safetensor::bytes_to_dense_f32(view.data(), view.dtype(), name)?,
        )
    };
    let mut names = st.names();
    names.sort();
    for name in &names {
        let t = tensor(name)?;
        assert!(t.data().iter().all(|v| v.is_finite()), "{name} not finite");
        let shown = if name.ends_with("norm.weight") {
            let mean = t.data().iter().sum::<f32>() / t.len() as f32;
            format!(" mean after +1 = {:.4}", mean + 1.0)
        } else {
            String::new()
        };
        eprintln!("G0 {name} {:?} rms={:.5}{shown}", t.shape(), rms(t.data()));
    }

    let trunk = crate::load_causal_decoder(&assets)?;
    let layer = trunk
        .layers
        .get(39)
        .ok_or_else(|| InferError::Config("layer 39 missing".to_string()))?;
    let AttentionBlock::Full(attention) = &layer.attention else {
        return Err(InferError::Config("layer 39 not full-attn".to_string()));
    };
    let Some(FeedForward::Moe(moe)) = layer.mlp.as_ref() else {
        return Err(InferError::Config("layer 39 not MoE".to_string()));
    };
    let (router, experts, _) = moe.routed_parts_for_test();
    let (trunk_gate, trunk_up, trunk_down) = experts[0].projections();
    let v_proj = attention
        .v_proj
        .as_ref()
        .ok_or_else(|| InferError::Config("layer 39 v_proj missing".to_string()))?;
    let gate_up = tensor("mtp.layers.0.mlp.experts.gate_up_proj")?;
    let down = tensor("mtp.layers.0.mlp.experts.down_proj")?;
    let half = gate_up.shape()[1] / 2 * gate_up.shape()[2];
    let expert_down = down.shape()[1] * down.shape()[2];
    let pairs: [(&str, Vec<f32>, &LinearWeight); 7] = [
        (
            "q_proj",
            tensor("mtp.layers.0.self_attn.q_proj.weight")?
                .data()
                .to_vec(),
            attention.q_proj.weight(),
        ),
        (
            "k_proj",
            tensor("mtp.layers.0.self_attn.k_proj.weight")?
                .data()
                .to_vec(),
            attention.k_proj.weight(),
        ),
        (
            "v_proj",
            tensor("mtp.layers.0.self_attn.v_proj.weight")?
                .data()
                .to_vec(),
            v_proj.weight(),
        ),
        (
            "o_proj",
            tensor("mtp.layers.0.self_attn.o_proj.weight")?
                .data()
                .to_vec(),
            attention.o_proj.weight(),
        ),
        (
            "router",
            tensor("mtp.layers.0.mlp.gate.weight")?.data().to_vec(),
            router.weight(),
        ),
        (
            "expert0.gate",
            gate_up.data()[..half].to_vec(),
            trunk_gate.weight(),
        ),
        (
            "expert0.up",
            gate_up.data()[half..2 * half].to_vec(),
            trunk_up.weight(),
        ),
    ];
    let mut checked = pairs
        .iter()
        .map(|(label, head, trunk)| Ok((*label, rms(head), rms(dense_of(trunk)?.data()))))
        .collect::<Result<Vec<_>>>()?;
    checked.push((
        "expert0.down",
        rms(&down.data()[..expert_down]),
        rms(dense_of(trunk_down.weight())?.data()),
    ));
    for (label, head, trunk) in checked {
        let ratio = head / trunk;
        eprintln!("G0 rms {label}: head={head:.5} trunk39={trunk:.5} ratio={ratio:.3}");
        assert!(
            (0.25..=4.0).contains(&ratio),
            "{label}: rapport RMS {ratio}"
        );
    }

    for (name, bits, bound) in [
        ("mtp.fc.weight", 8, 0.02),
        ("mtp.layers.0.self_attn.q_proj.weight", 8, 0.02),
        ("mtp.layers.0.self_attn.o_proj.weight", 8, 0.02),
        ("mtp.layers.0.mlp.shared_expert.down_proj.weight", 4, 0.15),
        ("mtp.layers.0.mlp.gate.weight", 8, 0.02),
        ("mtp.layers.0.mlp.shared_expert_gate.weight", 8, 0.02),
    ] {
        let error = quant_error(&tensor(name)?, bits)?;
        eprintln!("G0 quant u{bits} {name}: relative error {error:.4}");
        assert!(error < bound, "{name}: quantization error {error}");
    }
    let expert0 = Tensor::from_vec(
        vec![gate_up.shape()[1], gate_up.shape()[2]],
        gate_up.data()[..2 * half].to_vec(),
    )?;
    let error = quant_error(&expert0, 4)?;
    eprintln!("G0 quant u4 expert0.gate_up: relative error {error:.4}");
    assert!(error < 0.15);
    Ok(())
}

/// Identifier and ChatML tokens of an oracle prompt.
type OraclePrompt = (String, Vec<usize>);

/// Prompts of the JSON `{id: text}` named by `SARAGOSSA_RUST_MTP_ORACLE_PROMPTS`,
/// tokenized as ChatML. `Ok(None)` only if the variable is absent, and
/// never in strict mode (`SARAGOSSA_REQUIRE_REAL_MODELS=1`): a gate must
/// not pass without having measured. An unreadable file, invalid JSON or
/// a missing identifier are errors.
pub(super) fn oracle_prompts(
    assets: &crate::ModelAssets,
    ids: &[&str],
) -> Result<Option<Vec<OraclePrompt>>> {
    let path = crate::runtime_flags::env_var_os("SARAGOSSA_RUST_MTP_ORACLE_PROMPTS");
    let Some(path) = crate::test_support::require_real_model(
        path,
        "SARAGOSSA_RUST_MTP_ORACLE_PROMPTS pointing to prompts6.json",
    ) else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(&path)
        .map_err(|source| InferError::Config(format!("prompts oracle : {source}")))?;
    parse_oracle_prompts(&text, ids)?
        .into_iter()
        .map(|(id, prompt)| {
            let templated = crate::render_qwen_chatml(
                &[crate::ChatTemplateMessage::new("user", &prompt)],
                true,
                false,
            );
            let tokens = assets
                .encode_prompt(&templated)?
                .into_iter()
                .map(|token| {
                    usize::try_from(token)
                        .map_err(|_| InferError::Dimension(format!("token out of range : {token}")))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((id, tokens))
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

/// Selects `ids` from a JSON `{id: text}`, in the requested order.
fn parse_oracle_prompts(text: &str, ids: &[&str]) -> Result<Vec<(String, String)>> {
    let prompts: std::collections::HashMap<String, String> = serde_json::from_str(text)
        .map_err(|source| InferError::Config(format!("prompts oracle JSON : {source}")))?;
    ids.iter()
        .map(|id| {
            prompts
                .get(*id)
                .map(|prompt| ((*id).to_string(), prompt.clone()))
                .ok_or_else(|| InferError::Config(format!("oracle prompt {id} missing")))
        })
        .collect()
}

#[test]
fn oracle_prompts_reject_invalid_json_and_missing_ids() {
    assert!(matches!(
        parse_oracle_prompts("{pas du json", &["T1"]),
        Err(InferError::Config(_))
    ));
    assert!(matches!(
        parse_oracle_prompts(r#"{"T0": "a"}"#, &["T0", "T1"]),
        Err(InferError::Config(_))
    ));
    let selected = parse_oracle_prompts(r#"{"T0": "a", "T1": "b"}"#, &["T1", "T0"])
        .expect("invariant: both prompts present");
    assert_eq!(
        selected,
        vec![
            ("T1".to_string(), "b".to_string()),
            ("T0".to_string(), "a".to_string())
        ]
    );
}

/// Post-head hidden of each position `p` (input: normed final state `p`,
/// token `p + 1`), CPU runtime, committed history from position 0.
fn head_states(
    model: &CausalDecoder,
    head: &MtpHead,
    states: &Tensor,
    sequence: &[usize],
) -> Result<Vec<Vec<f32>>> {
    let mut cache = LayerKvCache::default();
    (0..sequence.len() - 1)
        .map(|position| {
            let row = Tensor::row(states.row_slice(position)?.to_vec())?;
            let post = model.mtp_head_forward(
                head,
                &row,
                sequence[position + 1],
                position,
                &mut cache,
                ForwardRuntime::cpu(),
            )?;
            Ok(post.data().to_vec())
        })
        .collect()
}

/// Argmax of the shared lm_head (same projection for all heads).
fn head_tokens(model: &CausalDecoder, posts: &[Vec<f32>]) -> Result<Vec<usize>> {
    let hidden = model.final_norm.data().len();
    let mut tokens = Vec::with_capacity(posts.len());
    for chunk in posts.chunks(64) {
        let rows = Tensor::from_vec(vec![chunk.len(), hidden], chunk.concat())?;
        let logits = model
            .lm_head
            .forward_with_runtime(&rows, model.forward_runtime())?;
        let (count, vocab) = logits.as_matrix()?;
        for row in 0..count {
            let values = &logits.data()[row * vocab..(row + 1) * vocab];
            let best = values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(index, _)| index);
            tokens.push(best);
        }
    }
    Ok(tokens)
}

/// G0 (draft quality) and G1 (quantization loss): top-1 agreement of the
/// depth-1 draft with greedy AR over ≥ 1024 generated positions, unquantized
/// f32 head against affine head, paired flips counted.
#[test]
#[ignore = "requires Metal, the 35B-A3B, SARAGOSSA_RUST_MTP_SIDECAR and the prompts"]
fn mtp_moe_draft_agreement_and_quantization_loss() -> Result<()> {
    let Some(dir) = model_dir() else {
        return Ok(());
    };
    let assets = crate::ModelAssets::load_local(&dir)?;
    let Some(prompts) = oracle_prompts(&assets, &AGREEMENT_PROMPTS)? else {
        eprintln!("skip: SARAGOSSA_RUST_MTP_ORACLE_PROMPTS missing");
        return Ok(());
    };
    let sidecar = sidecar_path(&assets)?;
    let model = crate::load_causal_decoder(&assets)?.with_metal_runtime()?;
    let hidden = model.final_norm.data().len();
    let cpu = MtpLoadContext::cpu();
    let dense =
        MtpHead::from_sidecar_with(&sidecar, &model.config, hidden, &cpu, MtpMoeQuant::Dense)?;
    let affine =
        MtpHead::from_sidecar_with(&sidecar, &model.config, hidden, &cpu, MtpMoeQuant::Affine)?;
    let options = GenerationOptions {
        stop_token_ids: Vec::new(),
        stop_sequences: Vec::new(),
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 0,
        token_constraint: None,
    };
    let (mut positions, mut dense_ok, mut affine_ok) = (0usize, 0usize, 0usize);
    let (mut lost, mut gained) = (0usize, 0usize);
    let mut cosines = Vec::new();
    for (id, prompt) in prompts {
        let generated =
            model.generate_greedy_cached_with_options(&prompt, AGREEMENT_NEW_TOKENS, &options)?;
        let sequence = [prompt.as_slice(), generated.as_slice()].concat();
        let raw = model
            .prefill_hidden_for_test(&sequence, Some(0))?
            .ok_or_else(|| InferError::Config("resident prefill unavailable".to_string()))?;
        let states = rms_norm(&raw, &model.final_norm, model.config.rms_eps)?;
        let dense_posts = head_states(&model, &dense, &states, &sequence)?;
        let affine_posts = head_states(&model, &affine, &states, &sequence)?;
        let dense_tokens = head_tokens(&model, &dense_posts)?;
        let affine_tokens = head_tokens(&model, &affine_posts)?;
        // The draft at position p proposes token p + 2: only count
        // the targets generated by AR.
        let first = prompt.len() - 2;
        let (mut local_dense, mut local_positions) = (0usize, 0usize);
        for p in first..sequence.len() - 2 {
            let target = sequence[p + 2];
            let d = dense_tokens[p] == target;
            let a = affine_tokens[p] == target;
            local_positions += 1;
            local_dense += usize::from(d);
            dense_ok += usize::from(d);
            affine_ok += usize::from(a);
            lost += usize::from(d && !a);
            gained += usize::from(!d && a);
            cosines.push(cosine(&dense_posts[p], &affine_posts[p]));
        }
        positions += local_positions;
        eprintln!(
            "G1 {id}: positions={local_positions} accord_f32={:.4}",
            local_dense as f32 / local_positions as f32
        );
    }
    let dense_rate = dense_ok as f32 / positions as f32;
    let affine_rate = affine_ok as f32 / positions as f32;
    let cos = median(cosines);
    eprintln!(
        "G0/G1 positions={positions} agreement_f32={dense_rate:.4} agreement_u4={affine_rate:.4} \
         flips lost={lost} gained={gained} median_cosine={cos:.5}"
    );
    assert!(positions >= 1024, "G1 : {positions} positions < 1024");
    assert!(dense_rate >= 0.5, "G0 : accord f32 {dense_rate} < 0,5");
    // Margin: measured loss of 0.1 point in u8 (1.5 in u4) over 1200 positions,
    // for a paired binomial standard deviation of about 0.4 point.
    assert!(
        dense_rate - affine_rate <= 0.02,
        "G1: quantization loss {} points",
        100.0 * (dense_rate - affine_rate)
    );
    Ok(())
}

/// Router logit gap between the 8th and 9th expert: below a threshold,
/// CPU and GPU may route differently without a bug.
fn router_margin(head: &MtpHead, mlp_input: &Tensor, router_bits: &mut Sha256) -> Result<f32> {
    let FeedForward::Moe(moe) = &head.layer.mlp else {
        return Err(InferError::Config("non-MoE MTP head".to_string()));
    };
    let (router, _, top_k) = moe.routed_parts_for_test();
    let mut logits = router
        .forward_with_runtime(mlp_input, ForwardRuntime::cpu())?
        .data()
        .to_vec();
    // Preserve expert order. Equal margins can hide a change of expert IDs.
    router_bits.update(bytemuck::cast_slice(&logits));
    logits.sort_by(|a, b| b.total_cmp(a));
    Ok(logits[top_k - 1] - logits[top_k])
}

/// G2 (GPU oracle): resident MoE MTP block against the CPU forward of the same
/// affine head, position by position on a generated text. Median cosine
/// ≥ 0.999; excluding router near-ties (8th/9th gap < 2e-2, counted, ≤ 33 %),
/// relative gap ≤ 2e-2 and identical argmax except for a logit near-tie.
#[test]
#[ignore = "requires Metal, the 35B-A3B, SARAGOSSA_RUST_MTP_SIDECAR and the prompts"]
fn mtp_moe_resident_block_matches_cpu_oracle() -> Result<()> {
    const POSITIONS: usize = 160;
    // u8 router: f32 scales on the CPU, bf16 on the GPU (Astra 9); the observed
    // logit gap stays below 1.4e-2 on the diverging positions.
    const ROUTER_TIE: f32 = 2e-2;
    let Some(dir) = model_dir() else {
        return Ok(());
    };
    let assets = crate::ModelAssets::load_local(&dir)?;
    let Some(prompts) = oracle_prompts(&assets, &["T1"])? else {
        eprintln!("skip: SARAGOSSA_RUST_MTP_ORACLE_PROMPTS missing");
        return Ok(());
    };
    sidecar_path(&assets)?;
    let model = crate::load_causal_decoder(&assets)?
        .with_metal_runtime()?
        .with_mtp_weights(&assets.mtp)?;
    let head = model
        .mtp
        .as_ref()
        .ok_or_else(|| InferError::Config("MTP head missing".to_string()))?;
    let options = GenerationOptions {
        stop_token_ids: Vec::new(),
        stop_sequences: Vec::new(),
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 0,
        token_constraint: None,
    };
    let (_, prompt) = &prompts[0];
    let generated = model.generate_greedy_cached_with_options(prompt, POSITIONS, &options)?;
    let sequence = [prompt.as_slice(), generated.as_slice()].concat();
    let raw = model
        .prefill_hidden_for_test(&sequence, Some(0))?
        .ok_or_else(|| InferError::Config("resident prefill unavailable".to_string()))?;
    let states = rms_norm(&raw, &model.final_norm, model.config.rms_eps)?;
    let hidden = model.final_norm.data().len();

    let (mut cache, _) = model.prefill_cache_state(&sequence[..1])?;
    assert!(model.setup_resident_full_decode(&mut cache, sequence.len() + 4, 0, false)?);
    let mut cpu_cache = LayerKvCache::default();
    let (mut cosines, mut ties, mut flips, mut max_rel) = (Vec::new(), 0usize, 0usize, 0f32);
    let mut router_bits = Sha256::new();
    let mut resident_bits = Sha256::new();
    let first = sequence.len() - 1 - POSITIONS.min(sequence.len() - 1);
    for position in 0..sequence.len() - 1 {
        let row = Tensor::row(states.row_slice(position)?.to_vec())?;
        let (cpu_post, mlp_input) = model.mtp_head_forward_parts(
            head,
            &row,
            sequence[position + 1],
            position,
            &mut cpu_cache,
            ForwardRuntime::cpu(),
        )?;
        assert!(model.start_mtp_resident_draft(&mut cache, &row, Some(position))?);
        let gpu_token =
            model.next_mtp_draft_resident(&mut cache, sequence[position + 1], position)?;
        let arena = cache
            .resident
            .as_ref()
            .and_then(|arena| arena.mtp.as_ref())
            .ok_or_else(|| InferError::Config("MTP arena missing".to_string()))?;
        // The draft writes `hidden_b` then flips `current_is_a`.
        let gpu_post = crate::metal_backend::read_f32_buffer(arena.hidden_b.buffer(), hidden)?;
        if position < first {
            continue;
        }
        let cos = cosine(cpu_post.data(), &gpu_post);
        cosines.push(cos);
        let margin = router_margin(head, &mlp_input, &mut router_bits)?;
        resident_bits.update(bytemuck::cast_slice(&gpu_post));
        let tie = margin < ROUTER_TIE;
        ties += usize::from(tie);
        let diff = cpu_post
            .data()
            .iter()
            .zip(&gpu_post)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        let rel = rms(&diff) / rms(cpu_post.data()).max(f32::MIN_POSITIVE);
        if !tie {
            max_rel = max_rel.max(rel);
        }
        let logits = model
            .lm_head
            .forward_with_runtime(&cpu_post, model.forward_runtime())?;
        let mut sorted = logits.data().to_vec();
        let cpu_token = logits
            .data()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(index, _)| index);
        sorted.sort_by(|a, b| b.total_cmp(a));
        let logit_tie = sorted[0] - sorted[1] < 1e-2;
        if cpu_token != gpu_token && !logit_tie && !tie {
            flips += 1;
        }
        if rel > 2e-2 {
            eprintln!(
                "G2 position {position}: cos={cos:.6} rel={rel:.4e} router_margin={margin:.3e}"
            );
        }
    }
    let count = cosines.len();
    let cos = median(cosines);
    // Keep the evidence even when a guard fails. The CPU router consumes
    // states from a GPU-generated sequence, which can differ between arms.
    eprintln!(
        "G2-bits sequence={:02x?} states={:02x?} cpu_router={:02x?} resident={:02x?}",
        Sha256::digest(bytemuck::cast_slice(&sequence)),
        Sha256::digest(bytemuck::cast_slice(states.data())),
        router_bits.finalize(),
        resident_bits.finalize(),
    );
    eprintln!(
        "G2 positions={count} median_cosine={cos:.6} max_rel_excl_ties={max_rel:.4e} \
         router_ties={ties} argmax_flips={flips}"
    );
    assert_eq!(count, POSITIONS, "G2: incomplete sample");
    assert!(cos >= 0.999, "G2: median cosine {cos}");
    assert!(max_rel <= 2e-2, "G2: relative gap {max_rel}");
    assert!(
        // 24 % measured on T1: the share depends on the generated text, hence the margin.
        ties * 3 <= count,
        "G2: {ties} router near-ties out of {count}"
    );
    assert_eq!(flips, 0, "G2: argmax GPU/CPU differ outside near-ties");
    Ok(())
}

/// Bench E6, no assertion (gate G5 is read from the output and red as of
/// today, docs/perf/mtp-pairwise.md): throughput of sampled MTP (lossless accept/reject, T = 0.7,
/// top-p 0.95) against sampled AR, ABBA in the same process, on
/// T0, T1 and T6, 400 tokens. The pairwise harness refuses T > 0; the distributional
/// correctness remains that of the `mtp_sampled_*` tests. Depth:
/// `SARAGOSSA_RUST_MTP_ORACLE_DEPTH` (default 2).
#[test]
#[ignore = "bench: requires Metal, the 35B-A3B, SARAGOSSA_RUST_MTP_SIDECAR and the prompts"]
fn mtp_moe_sampled_bench_vs_ar() -> Result<()> {
    const PAIRS: usize = 6;
    const NEW_TOKENS: usize = 400;
    let Some(dir) = model_dir() else {
        return Ok(());
    };
    let assets = crate::ModelAssets::load_local(&dir)?;
    let Some(prompts) = oracle_prompts(&assets, &["T0", "T1", "T6"])? else {
        eprintln!("skip: SARAGOSSA_RUST_MTP_ORACLE_PROMPTS missing");
        return Ok(());
    };
    let depth = crate::runtime_flags::env_var("SARAGOSSA_RUST_MTP_ORACLE_DEPTH")
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(2);
    sidecar_path(&assets)?;
    let model = crate::load_causal_decoder(&assets)?
        .with_metal_runtime()?
        .with_mtp_weights(&assets.mtp)?;
    let options = GenerationOptions {
        stop_token_ids: Vec::new(),
        stop_sequences: Vec::new(),
        temperature: 0.7,
        top_p: 0.95,
        top_k: 0,
        seed: 11,
        token_constraint: None,
    };
    let ar = |prompt: &[usize]| -> Result<f64> {
        let out = model.generate_greedy_timed_with_options(prompt, NEW_TOKENS, &options)?;
        Ok(out.timings.decode_tokens as f64 / out.timings.decode.as_secs_f64().max(1e-9))
    };
    let mtp = |prompt: &[usize]| -> Result<(f64, usize, usize)> {
        let out = model.generate_greedy_mtp_core(prompt, NEW_TOKENS, &options, depth, |_| true)?;
        let rate = out.tokens.len() as f64 / out.loop_duration.as_secs_f64().max(1e-9);
        Ok((rate, out.stats.accepted, out.stats.proposed))
    };
    for (id, prompt) in prompts {
        ar(&prompt)?;
        mtp(&prompt)?;
        let mut ratios = Vec::with_capacity(PAIRS);
        let (mut accepted, mut proposed) = (0usize, 0usize);
        for pair in 0..PAIRS {
            let (a, (m, acc, prop)) = if pair % 2 == 0 {
                let a = ar(&prompt)?;
                (a, mtp(&prompt)?)
            } else {
                let m = mtp(&prompt)?;
                (ar(&prompt)?, m)
            };
            accepted += acc;
            proposed += prop;
            ratios.push((m / a) as f32);
            eprintln!("E6 {id} pair={pair} ar={a:.1} mtp={m:.1} tok/s");
        }
        eprintln!(
            "E6 {id} depth={depth} median_ratio={:.3} acceptance={accepted}/{proposed}",
            median(ratios)
        );
    }
    Ok(())
}

/// MTPLX 35B-A3B head (`mtp.safetensors`, unstacked u4 gs32 experts,
/// requantized to u4 gs64 at load): MTP greedy must match AR and accept drafts
/// on a short prompt. Variable: `SARAGOSSA_RUST_MTP_UNSTACKED_TEST_MODEL`.
#[test]
#[ignore = "requires Metal and the MTPLX 35B-A3B (SARAGOSSA_RUST_MTP_UNSTACKED_TEST_MODEL)"]
fn mtplx_unstacked_head_accepts_drafts() -> Result<()> {
    let dir = crate::runtime_flags::env_var_os("SARAGOSSA_RUST_MTP_UNSTACKED_TEST_MODEL")
        .map(PathBuf::from)
        .filter(|path| path.is_dir());
    let Some(dir) = crate::test_support::require_real_model(
        dir,
        "SARAGOSSA_RUST_MTP_UNSTACKED_TEST_MODEL pointing to the MTPLX 35B-A3B",
    ) else {
        return Ok(());
    };
    let assets = crate::ModelAssets::load_local(&dir)?;
    let model = crate::load_causal_decoder(&assets)?
        .with_metal_runtime()?
        .with_mtp_weights(&assets.mtp)?;
    let templated = crate::render_qwen_chatml(
        &[crate::ChatTemplateMessage::new(
            "user",
            "Write a Python function that returns the n-th Fibonacci number.",
        )],
        true,
        false,
    );
    let prompt = assets
        .encode_prompt(&templated)?
        .into_iter()
        .map(|token| {
            usize::try_from(token)
                .map_err(|_| InferError::Dimension(format!("token out of range: {token}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let options = GenerationOptions {
        stop_token_ids: Vec::new(),
        stop_sequences: Vec::new(),
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 0,
        token_constraint: None,
    };
    let ar = model.generate_greedy_cached_with_options(&prompt, 128, &options)?;
    // Fixed depth without lookup: every accepted draft comes from the head.
    let mtp = crate::runtime_flags::with_mtp_fixed_depth_override(|| {
        model.generate_greedy_mtp_batched_with_options(&prompt, 128, &options, 1)
    })?;
    let rate = mtp.stats.accepted as f32 / mtp.stats.proposed.max(1) as f32;
    eprintln!(
        "MTPLX unstacked: accepted={}/{} ({rate:.3}) verifications={}",
        mtp.stats.accepted, mtp.stats.proposed, mtp.stats.verifications
    );
    assert_eq!(mtp.tokens, ar, "MTP diverges from AR");
    // A doubled norm offset or a scrambled expert stack drops the first-draft
    // acceptance far below this floor; a sound head sits well above it.
    assert!(
        rate >= 0.5,
        "MTPLX head first-draft acceptance {rate} < 0.5"
    );
    Ok(())
}
