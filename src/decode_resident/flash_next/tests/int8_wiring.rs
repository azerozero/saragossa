//! Independent checkpoint oracle for the Card 20 production-path snapshots.
//! No converted weights, quantizer output or int8 oracle helpers are read.
use std::collections::{BTreeMap, BTreeSet};

use super::{diag_ids, DiagResult, FlashNextSession};
use crate::metal_backend::na_int8_prefill::wiring::{capture, Call, Segment};
use crate::qwen_loader::qwen4_exp::{Qwen4ExpCheckpoint, Qwen4ExpLayerKind};
use crate::runtime_flags::qwen4_int8::{with_mode, PrefillInt8};
use crate::AffineQuantizedTensor;

pub(super) fn run() -> DiagResult {
    let dir = crate::runtime_flags::env_var("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("SARAGOSSA_QWEN4EXP_DIR is not set")?;
    let ids = diag_ids()?;
    let ids = &ids[..ids.len().min(512)];
    if ids.len() < 2 {
        return Err("int8 wiring needs at least two prompt ids for row prefill".into());
    }
    let checkpoint = Qwen4ExpCheckpoint::open(std::path::Path::new(&dir))?;
    if checkpoint.config.layer_kinds.len() != 40 {
        return Err("int8 wiring expects the 40-layer Qwen4-35B trunk".into());
    }
    let mut failures = Vec::new();
    for (label, mode) in [
        ("dense", PrefillInt8::Dense),
        ("all-exact", PrefillInt8::AllExact),
        ("all-exact-g64", PrefillInt8::AllExactG64),
        ("all-exact-g64-keep", PrefillInt8::AllExactG64Keep),
        ("all-exact-g64-dx", PrefillInt8::AllExactG64Dx),
        ("all-exact-g64-dx-keep", PrefillInt8::AllExactG64DxKeep),
        (
            "all-exact-g64-dx-keep-sink",
            PrefillInt8::AllExactG64DxKeepSink,
        ),
    ] {
        // Build scope from the checkpoint and an explicit inventory, not from
        // registered aliases or captured names: absent dispatches must fail.
        let expected =
            if mode.sink() && crate::runtime_flags::qwen4_int8::sink_settings()?.n0 >= ids.len() {
                // Every chunk uses the original dispatcher, so no int8 call exists.
                BTreeSet::new()
            } else {
                expected_names(&checkpoint, mode)?
            };
        eprintln!(
            "WIRING_BEGIN,{label},prompt_rows={},prefill_rows=1024",
            ids.len()
        );
        let calls = with_mode(mode, || {
            capture(|| {
                let mut ckpt = Qwen4ExpCheckpoint::open(std::path::Path::new(&dir))?;
                ckpt.config.mtp_layers = 0;
                let mut session =
                    FlashNextSession::open(ckpt, ids.len(), Some(&crate::MemoryGuard::process()))?;
                session.prefill_with_rows(ids, 1024)
            })
        })?;
        // The session has completed and released its weights. Retain only
        // sampled rows; read one original matrix/expert at a time below.
        failures.extend(check_mode(&checkpoint, label, mode, &expected, calls)?);
    }
    assert!(
        failures.is_empty(),
        "int8 wiring failures:\n{}",
        failures.join("\n")
    );
    Ok(())
}

/// Explicit counterpart of weights/int8.rs, including its whole-DeltaNet
/// alias keep rule and dedicated HC-down exclusion. Do not derive this from
/// the registry: doing so would turn a missing loader hook into a passing test.
fn expected_names(
    ckpt: &Qwen4ExpCheckpoint,
    mode: PrefillInt8,
) -> Result<BTreeSet<String>, Box<dyn std::error::Error>> {
    let keep = [
        "mlp.shared_expert_gate",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "attn_hyper_connection.input_mix_weight_up",
        "attn_hyper_connection.input_mix_weight_down",
        "mlp_hyper_connection.input_mix_weight_up",
        "mlp_hyper_connection.input_mix_weight_down",
        "self_attn.indexer.index_qk_proj",
    ];
    let mut names = BTreeSet::new();
    for (layer, kind) in ckpt.config.layer_kinds.iter().enumerate() {
        let prefix = format!("language_model.model.layers.{layer}.");
        let mut projections = vec![
            "attn_hyper_connection.input_mix_weight_up",
            "attn_hyper_connection.input_mix_weight_down",
            "mlp_hyper_connection.input_mix_weight_up",
            "mlp_hyper_connection.input_mix_weight_down",
            "mlp.gate",
            "mlp.shared_expert_gate",
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj",
        ];
        projections.extend_from_slice(match kind {
            Qwen4ExpLayerKind::Linear => &[
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.in_proj_b",
                "linear_attn.in_proj_a",
                "linear_attn.out_proj",
            ],
            Qwen4ExpLayerKind::Full => &[
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "self_attn.indexer.index_qk_proj",
            ],
        });
        for projection in projections {
            if mode.keep_sensitive() && keep.contains(&projection) {
                continue;
            }
            let name = format!("{prefix}{projection}");
            // This API only selects original u8 checkpoint tensors; notably
            // the bf16 mlp.gate does not belong to the int8 scope.
            if let Some(source) = ckpt.prefill_int8_dense_source(&name)? {
                let words = *source.packed_shape().last().ok_or("missing packed width")?;
                if projection.ends_with("input_mix_weight_down")
                    && source.group_size() == 64
                    && words.is_multiple_of(8)
                {
                    continue;
                }
                names.insert(name);
            }
        }
        if mode != PrefillInt8::Dense {
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                names.insert(format!("{prefix}mlp.switch_mlp.{projection}"));
            }
        }
    }
    Ok(names)
}

#[derive(Default)]
struct ErrorStats {
    calls: usize,
    rows: usize,
    squared_error: f64,
    squared_reference: f64,
    max_abs: f64,
    nonfinite: bool,
}

impl ErrorStats {
    fn add(&mut self, got: f32, reference: f64) {
        let delta = f64::from(got) - reference;
        if !delta.is_finite() || !reference.is_finite() {
            self.nonfinite = true;
            return;
        }
        self.squared_error += delta * delta;
        self.squared_reference += reference * reference;
        self.max_abs = self.max_abs.max(delta.abs());
    }

    fn relative(&self) -> f64 {
        if self.nonfinite {
            return f64::INFINITY;
        }
        if self.squared_reference == 0.0 {
            return if self.squared_error == 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
        }
        (self.squared_error / self.squared_reference).sqrt()
    }

    fn print(&self, prefix: &str, mode: &str, name: &str) {
        let max_abs = if self.nonfinite {
            f64::INFINITY
        } else {
            self.max_abs
        };
        eprintln!(
            "{prefix},{mode},{name},{},{},{:.9e},{max_abs:.9e}",
            self.calls,
            self.rows,
            self.relative()
        );
    }
}

fn check_mode(
    ckpt: &Qwen4ExpCheckpoint,
    label: &str,
    mode: PrefillInt8,
    expected: &BTreeSet<String>,
    calls: Vec<Call>,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let mut stats = BTreeMap::<String, ErrorStats>::new();
    for call in calls {
        if mode.sink() {
            eprintln!(
                "WIRING_SINK,{label},{:?},excluded_slots={},captured_rows={}",
                call.segments,
                call.sink_excluded,
                call.rows.len()
            );
        } else if call.sink_excluded != 0 {
            return Err("non-sink arm excluded rows".into());
        }
        let activations = activations(&call, mode)?;
        for segment in &call.segments {
            if call.alias_row + segment.column != segment.concat_row + segment.tensor_row {
                return Err(
                    format!("{}: inconsistent concatenated row offsets", segment.name).into(),
                );
            }
            let entry = stats.entry(segment.name.clone()).or_default();
            entry.calls += 1;
            entry.rows += call.rows.len();
            compare(
                ckpt,
                &call,
                segment,
                &activations,
                entry,
                mode.dense_exact(),
            )?;
        }
    }
    let captured: BTreeSet<_> = stats.keys().cloned().collect();
    let routed_count =
        |names: &BTreeSet<String>| names.iter().filter(|n| n.contains(".switch_mlp.")).count();
    let got_routed = routed_count(&captured);
    let want_routed = routed_count(expected);
    eprintln!(
        "WIRING_COUNTS,{label},expected={},captured={},dense_expected={},dense_captured={},routed_expected={want_routed},routed_captured={got_routed}",
        expected.len(), captured.len(), expected.len() - want_routed, captured.len() - got_routed,
    );
    for (name, entry) in &stats {
        entry.print("WIRING", label, name);
    }
    let mut worst: Vec<_> = stats.iter().collect();
    worst.sort_by(|(an, a), (bn, b)| b.relative().total_cmp(&a.relative()).then(an.cmp(bn)));
    for (name, entry) in worst.into_iter().take(5) {
        entry.print("WIRING_WORST", label, name);
    }
    let mut failures = Vec::new();
    for name in expected.difference(&captured) {
        eprintln!("WIRING_MISSING,{label},{name}");
        failures.push(format!("{label}: missing {name}"));
    }
    for name in captured.difference(expected) {
        eprintln!("WIRING_EXTRA,{label},{name}");
        failures.push(format!("{label}: extra {name}"));
    }
    for (name, entry) in stats {
        if entry.relative() > 1e-5 || !entry.relative().is_finite() {
            failures.push(format!(
                "{label}: {name} rel_err={:.9e} > 1e-5",
                entry.relative()
            ));
        }
    }
    Ok(failures)
}

struct Activation {
    q: Vec<f64>,
    /// One scale and original-input sum per 64-K group, even in token mode.
    scales: Vec<f64>,
    sums: Vec<f64>,
}

fn activations(
    call: &Call,
    mode: PrefillInt8,
) -> Result<Vec<Activation>, Box<dyn std::error::Error>> {
    if call.k == 0
        || !call.k.is_multiple_of(64)
        || (!mode.sink() && call.rows.is_empty())
        || call.rows.len() > 64
        || call.values.len() != call.rows.len() * (call.k + call.n)
        || (!mode.sink() && call.rows.first() != Some(&0))
        || call
            .experts
            .as_ref()
            .is_some_and(|e| e.len() != call.rows.len())
    {
        return Err("invalid int8 wiring snapshot shape or sampling".into());
    }
    let g64 = mode.activation_g64();
    let mut result = Vec::with_capacity(call.rows.len());
    for record in call.values.chunks_exact(call.k + call.n) {
        let x = &record[..call.k];
        if x.iter().any(|v| !v.is_finite()) {
            return Err(format!("{:?}: nonfinite original f32 input", call.segments).into());
        }
        let token_max = x.iter().map(|&v| f64::from(v).abs()).fold(0.0, f64::max);
        let mut row = Activation {
            q: Vec::with_capacity(call.k),
            scales: Vec::new(),
            sums: Vec::new(),
        };
        for group in x.chunks_exact(64) {
            let maximum = if g64 {
                group
                    .iter()
                    .map(|&v| f64::from(v).abs())
                    .fold(0.0, f64::max)
            } else {
                token_max
            };
            // The stored scale and the activation division are f32, as in the
            // recipe; the dot products and the weights below use f64.
            let scale = f64::from((maximum / 127.0) as f32);
            row.scales.push(scale);
            row.sums.push(group.iter().map(|&v| f64::from(v)).sum());
            row.q
                .extend(group.iter().map(|&v| quantized_activation(v, scale)));
        }
        result.push(row);
    }
    Ok(result)
}

/// The recipe divides activations in f32 (x / sa with sa an f32), then rounds
/// half to even; an f64 division would move values that sit on a rounding
/// boundary by one integer step and report it as a wiring error.
fn quantized_activation(value: f32, scale: f64) -> f64 {
    let scale = scale as f32;
    if scale == 0.0 {
        0.0
    } else {
        f64::from((value / scale).round_ties_even().clamp(-127.0, 127.0))
    }
}

fn quantized(value: f64, scale: f64) -> f64 {
    if scale == 0.0 {
        0.0
    } else {
        (value / scale).round_ties_even().clamp(-127.0, 127.0)
    }
}

fn compare(
    ckpt: &Qwen4ExpCheckpoint,
    call: &Call,
    segment: &Segment,
    activations: &[Activation],
    stats: &mut ErrorStats,
    dense_exact: bool,
) -> DiagResult {
    // Group sampled rows by expert so only one original expert is resident
    // on the host at a time, regardless of the checkpoint's expert count.
    let mut rows = BTreeMap::<Option<usize>, Vec<usize>>::new();
    for sample in 0..call.rows.len() {
        let expert = call.experts.as_ref().map(|e| e[sample]);
        if expert.is_some_and(|e| e >= ckpt.config.experts) {
            return Err(format!("{}: expert {expert:?} out of range", segment.name).into());
        }
        rows.entry(expert).or_default().push(sample);
    }
    for (expert, samples) in rows {
        let weight = ckpt.quantized(&segment.name, expert)?;
        let routed = expert.is_some();
        validate_weight(&weight, call, segment, routed)?;
        let scales = weight.scales_f32();
        let biases = weight.biases_f32();
        let groups = call.k / weight.group_size();
        for col in 0..segment.columns {
            let channel = segment.tensor_row + col;
            let mut codes = Vec::with_capacity(call.k);
            for j in 0..call.k {
                let cell = channel * call.k + j;
                let bits = weight.bits();
                let per_word = 32 / bits;
                let code = (weight.packed_data()[cell / per_word] >> ((cell % per_word) * bits))
                    & ((1_u32 << bits) - 1);
                let g = channel * groups + j / weight.group_size();
                codes.push(if routed {
                    f64::from(code) - 8.0
                } else if dense_exact {
                    f64::from(code) - 128.0
                } else {
                    f64::from(scales[g]) * f64::from(code) + f64::from(biases[g])
                });
            }
            let channel_scale = if routed || dense_exact {
                1.0
            } else {
                let maximum = codes.iter().copied().map(f64::abs).fold(0.0, f64::max);
                let scale = f64::from((maximum / 127.0) as f32);
                for code in &mut codes {
                    *code = quantized(*code, scale);
                }
                scale
            };
            for &sample in &samples {
                let a = &activations[sample];
                let mut reference = 0.0;
                for g in 0..call.k / 64 {
                    let start = g * 64;
                    let dot: f64 = codes[start..start + 64]
                        .iter()
                        .zip(&a.q[start..start + 64])
                        .map(|(w, x)| w * x)
                        .sum();
                    if routed || dense_exact {
                        // gs128 shares its original scale across two activation
                        // blocks; tensor_row already accounts for alias offsets.
                        let wg = channel * groups + g * 64 / weight.group_size();
                        let s = f64::from(scales[wg]);
                        let b = f64::from(biases[wg]);
                        let zero = if routed { 8.0 } else { 128.0 };
                        reference += s * dot * a.scales[g] + (b + zero * s) * a.sums[g];
                    } else {
                        reference += dot * a.scales[g];
                    }
                }
                reference *= channel_scale;
                let got = call.values[sample * (call.k + call.n) + call.k + segment.column + col];
                stats.add(got, reference);
            }
        }
    }
    Ok(())
}

fn validate_weight(
    weight: &AffineQuantizedTensor,
    call: &Call,
    segment: &Segment,
    routed: bool,
) -> DiagResult {
    let [n, k] = weight.shape() else {
        return Err("checkpoint weight is not a matrix".into());
    };
    if *k != call.k
        || segment.tensor_row + segment.columns > *n
        || segment.column + segment.columns > call.n
        || weight.bits() != if routed { 4 } else { 8 }
        || (routed && weight.group_size() != 64)
        || (!routed && !matches!(weight.group_size(), 64 | 128))
        || weight
            .scales_f32()
            .iter()
            .chain(weight.biases_f32().iter())
            .any(|x| !x.is_finite())
    {
        return Err(format!(
            "{}: checkpoint/dispatch shape, format or metadata mismatch",
            segment.name
        )
        .into());
    }
    Ok(())
}

/// Compare the production loader, including the pair/concat choice used by
/// decode. Separate loads have different allocations, so compare exact bytes
/// and buffer variants rather than their addresses.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR; GPU/CPU lock required"]
fn qwen4_int8_dense_exact_decode_weights_unchanged() -> DiagResult {
    use crate::decode_resident::flash_next::weights::{FlashNextWeights, MixerWeights};
    use crate::metal_backend::{
        read_f32_buffer, MetalExecutor, MetalLinearAttnResidentPairWeights,
        MetalLinearWeightBuffers,
    };
    let dir = crate::runtime_flags::env_var("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("SARAGOSSA_QWEN4EXP_DIR is not set")?;
    #[derive(Debug, PartialEq)]
    struct DenseSnapshot {
        name: String,
        rows: usize,
        cols: usize,
        rhs: Vec<u32>,
        rhs_bf16: Option<Vec<u32>>,
    }
    let snapshot = |name: String,
                    weight: &MetalLinearWeightBuffers|
     -> Result<DenseSnapshot, Box<dyn std::error::Error>> {
        let MetalLinearWeightBuffers::Dense {
            rhs,
            rhs_bf16,
            out_dim,
            in_dim,
        } = weight
        else {
            return Err(format!("{name}: decode must retain expanded f32 storage").into());
        };
        let bits = |buffer: &metal::Buffer| -> crate::Result<Vec<u32>> {
            Ok(read_f32_buffer(buffer, buffer.length() as usize / 4)?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        Ok(DenseSnapshot {
            name,
            rows: *out_dim,
            cols: *in_dim,
            rhs: bits(rhs)?,
            rhs_bf16: rhs_bf16.as_ref().map(bits).transpose()?,
        })
    };
    let load = |selected| -> Result<Vec<DenseSnapshot>, Box<dyn std::error::Error>> {
        with_mode(selected, || {
            let executor = MetalExecutor::new()?;
            executor.prepare_cpu_weight_release();
            let mut checkpoint = Qwen4ExpCheckpoint::open(std::path::Path::new(&dir))?;
            checkpoint.config.mtp_layers = 0;
            let weights = FlashNextWeights::load(
                &executor,
                &checkpoint,
                Some(&crate::MemoryGuard::process()),
            )?;
            if selected.dense_exact() {
                let expected = checkpoint.prefill_int8_bytes("language_model.model.layers.");
                let actual = executor.qwen4_int8_extra_bytes()?;
                assert_eq!((actual.0 as u64, actual.1 as u64), expected);
            }
            let mut result = Vec::new();
            let mut linear_layers = 0;
            for (index, layer) in weights.layers.iter().enumerate() {
                result.push(snapshot(
                    format!("{index}.shared_expert_gate"),
                    layer.moe.int8_dense_targets()[1],
                )?);
                if let MixerWeights::Linear(w) = &layer.mixer {
                    linear_layers += 1;
                    match &w.beta_gate {
                        MetalLinearAttnResidentPairWeights::Concat(weight) => {
                            result.push(snapshot(format!("{index}.in_proj_b/a"), weight)?);
                        }
                        MetalLinearAttnResidentPairWeights::Split { first, second } => {
                            result.push(snapshot(format!("{index}.in_proj_b"), first)?);
                            result.push(snapshot(format!("{index}.in_proj_a"), second)?);
                        }
                    }
                    if let Some(full) = &w.full {
                        result.push(snapshot(format!("{index}.qkv/z/b/a"), &full.in_proj)?);
                    }
                    if let Some(zba) = &w.z_beta_gate {
                        result.push(snapshot(format!("{index}.z/b/a"), zba)?);
                    }
                }
            }
            assert!(linear_layers > 0);
            Ok(result)
        })
    };
    let baseline = load(PrefillInt8::Off)?;
    for selected in [
        PrefillInt8::AllExactG64Dx,
        PrefillInt8::AllExactG64DxKeep,
        PrefillInt8::AllExactG64DxKeepSink,
    ] {
        assert_eq!(
            load(selected)?,
            baseline,
            "decode storage changed under {selected:?}"
        );
    }
    Ok(())
}
