//! Compare the actual row kernels in execution order. Slot order, membership
//! and the numeric difference of a given expert are separate observations.

use super::*;
use serde_json::Value;

fn words<'a>(layer: &'a Layer, name: &str, row: usize) -> &'a [u32] {
    let data = &layer[name];
    assert_eq!(data.len() % IDS.len(), 0);
    let width = data.len() / IDS.len();
    &data[row * width..(row + 1) * width]
}

fn values<'a>(layer: &'a Layer, name: &str, row: usize) -> &'a [f32] {
    bytemuck::cast_slice(words(layer, name, row))
}

pub(super) fn check_taps(arm: &str, layers: &[Layer], packed: &Tensor) -> Result<()> {
    let path = std::env::var_os("SARAGOSSA_QWEN4EXP_DIR").expect("invariant: open target");
    let cpu = Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(Path::new(&path))?);
    let width = cpu.checkpoint().config.hc_width();
    for (slot, &tap) in TARGET_TAPS.iter().enumerate() {
        let index = tap + crate::qwen4_exp::DFLASH_TAP_LAYER_OFFSET;
        let layer = &layers[index];
        let input = Tensor::from_vec(
            vec![IDS.len(), width],
            bytemuck::cast_slice(&layer["input"]).to_vec(),
        )?;
        let expected = cpu.attention_hc_input(index, &input)?;
        for row in 0..IDS.len() {
            let actual = &packed.row_slice(row)?[slot * HIDDEN..(slot + 1) * HIDDEN];
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(actual),
                words(layer, "attention_hc", row)
            );
            let diff = delta(actual, expected.row_slice(row)?);
            eprintln!(
                "{}",
                json!({"event": "tap_vs_cpu_hc", "arm": arm, "layer": index,
                "row": row, "slot": slot, "delta": diff})
            );
            assert!(
                diff.relative_l2 < 1e-4,
                "{arm} layer {index} row {row}: CPU HC input"
            );
        }
    }
    Ok(())
}

/// Invert the padded GPU permutation. Each original slot must be visited once
/// and its tile must select the expert that was routed to that slot.
fn permutation(layer: &Layer) -> Vec<usize> {
    let ids = &layer["ids"];
    let (perm, tiles) = (&layer["perm"], &layer["tiles"]);
    assert_eq!(perm.len() % tiles.len(), 0);
    let tile_m = perm.len() / tiles.len();
    let mut positions = vec![usize::MAX; ids.len()];
    for (p, &slot) in perm.iter().enumerate().filter(|(_, s)| **s != u32::MAX) {
        let slot = slot as usize;
        assert_eq!(positions[slot], usize::MAX, "duplicate slot {slot}");
        assert_eq!(tiles[p / tile_m], ids[slot], "wrong expert for slot {slot}");
        positions[slot] = p;
    }
    assert!(!positions.contains(&usize::MAX), "missing routed slot");
    positions
}

fn routing(layer: &Layer, row: usize, forced: bool) -> Result<Value> {
    let logits = values(layer, "logits", row);
    let ids = words(layer, "ids", row);
    let scores = values(layer, "scores", row);
    let (top, ninth, margin) = crate::qwen4_exp::topk_boundary(logits, K)?;
    assert_eq!(ids.len(), K);
    assert_eq!(scores.len(), K);
    assert!(scores.iter().all(|s| s.is_finite() && *s >= 0.0));
    let padded = layer
        .contains_key("perm")
        .then(|| permutation(layer)[row * K..(row + 1) * K].to_vec());
    Ok(
        json!({"logits": logits, "ids": ids, "scores": scores, "cpu_top8": top,
        "forced": forced, "matches_cpu": ids == top, "ninth": ninth,
        "logit_margin_8_9": margin, "slot_to_padded_row": padded}),
    )
}

const BOUND: f32 = 5e-2;

#[derive(Default, serde::Serialize)]
struct SlotChecks {
    checked: usize,
    explained: usize,
    worst_other: f32,
    unexplained: Vec<(usize, usize, usize, u32)>,
}

impl SlotChecks {
    fn record(&mut self, location: (usize, usize, usize, u32), error: f32, explained: bool) {
        self.checked += 1;
        if explained {
            self.explained += 1;
        } else {
            self.worst_other = self.worst_other.max(error);
            if error >= BOUND {
                self.unexplained.push(location);
            }
        }
    }
}

fn max_relative(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    assert!(actual.iter().chain(expected).all(|x| x.is_finite()));
    actual
        .iter()
        .zip(expected)
        .map(|(x, y)| (x - y).abs() / y.abs().max(1e-3))
        .fold(0.0, f32::max)
}

/// Compare each grouped output with the local BF16 oracle on its own input.
/// A free-routing slot can move or disappear in the gather control.
fn experts(
    ckpt: &Qwen4ExpCheckpoint,
    index: usize,
    row: usize,
    fast: &Layer,
    reference: &Layer,
    checks: &mut SlotChecks,
) -> Result<Value> {
    let inter = ckpt.config.moe_inter;
    let capture: &[[f32; 4]] = bytemuck::cast_slice(values(fast, "swiglu", row));
    assert_eq!(capture.len(), K * inter);
    assert!(
        capture.iter().flatten().all(|v| v.is_finite()),
        "incomplete SwiGLU trace at layer {index}, row {row}"
    );
    let mut slots = Vec::new();
    let mut combined = vec![0.0; HIDDEN];
    let mut routed = vec![0.0; HIDDEN];
    let mut worst = 0.0_f32;
    for (slot, &id) in words(fast, "ids", row).iter().enumerate() {
        let y = &values(fast, "down", row)[slot * HIDDEN..(slot + 1) * HIDDEN];
        let expert = oracle::Expert::new(ckpt, index, id, values(fast, "moe_hc", row))?;
        let expected = &expert.output;
        let error = max_relative(y, expected);
        worst = worst.max(error);
        let explained = if error >= BOUND {
            let evidence = expert.diagnose(&capture[slot * inter..(slot + 1) * inter], y);
            eprintln!(
                "{}",
                json!({"event": "bf16_slot", "layer": index, "row": row,
                "slot": slot, "expert": id, "max_relative": error, "diagnosis": evidence})
            );
            evidence.explained
        } else {
            false
        };
        checks.record((index, row, slot, id), error, explained);
        let other = words(reference, "ids", row).iter().position(|&e| e == id);
        let matched = other.map(|s| {
            delta(
                y,
                &values(reference, "down", row)[s * HIDDEN..(s + 1) * HIDDEN],
            )
        });
        slots.push(
            json!({"id": id, "reference_slot": other, "vs_same_expert": matched,
            "vs_bf16": delta(y, expected), "max_relative": error, "bf16_pass": error < BOUND}),
        );
        let score = values(fast, "scores", row)[slot];
        for i in 0..HIDDEN {
            combined[i] += score * y[i];
            routed[i] += score * expected[i];
        }
    }
    let routed_error = max_relative(&combined, &routed);
    let gate = crate::qwen4_exp::math::sigmoid(values(fast, "shared_gate", row)[0]);
    for (out, shared) in combined.iter_mut().zip(values(fast, "shared_down", row)) {
        *out += gate * shared;
    }
    Ok(
        json!({"slots": slots, "bf16_bound": BOUND, "routed_max_relative": routed_error,
        "bf16_pass": worst.max(routed_error) < BOUND,
        "combine_vs_cpu": delta(values(fast, "combine", row), &combined)}),
    )
}

#[derive(Default, serde::Serialize)]
struct First {
    difference: Option<(usize, &'static str)>,
    activation_l2_at_least_1pct: Option<(usize, &'static str)>,
    membership_change: Option<usize>,
}

impl First {
    fn observe(&mut self, index: usize, row: usize, layer: &Layer, reference: &Layer) -> Value {
        let mut metrics = json!({});
        let ids = words(layer, "ids", row);
        let other = words(reference, "ids", row);
        let changed = ids.iter().any(|id| !other.contains(id));
        if changed {
            self.membership_change.get_or_insert(index);
        }
        for name in [
            "input",
            "attention_hc",
            "attention",
            "attention_residual",
            "moe_hc",
            "logits",
            "ids",
            "scores",
            "down",
            "shared_gate",
            "shared_down",
            "combine",
            "residual",
        ] {
            if words(layer, name, row) != words(reference, name, row) {
                self.difference.get_or_insert((index, name));
            }
            if name == "ids" {
                metrics["order_changed"] = json!(ids != other);
                metrics["membership_changed"] = json!(changed);
                continue;
            }
            let diff = delta(values(layer, name, row), values(reference, name, row));
            // A slot permutation alone can make the flattened expert tensor
            // look very different. Track amplification on trunk activations.
            if matches!(
                name,
                "attention_hc"
                    | "attention"
                    | "attention_residual"
                    | "moe_hc"
                    | "combine"
                    | "residual"
            ) && diff.relative_l2 >= 1e-2
            {
                self.activation_l2_at_least_1pct
                    .get_or_insert((index, name));
            }
            metrics[name] = json!(diff);
        }
        metrics
    }
}

#[test]
fn cpu_trace_distinguishes_bits_order_and_membership() -> Result<()> {
    let mut control = Layer::new();
    let logits = [7., 6., 5., 4., 3., 2., 1., -0., 0.];
    control.insert("logits".into(), logits.map(f32::to_bits).repeat(2));
    control.insert("ids".into(), (0..K as u32).collect::<Vec<_>>().repeat(2));
    control.insert("scores".into(), vec![0.125_f32.to_bits(); 2 * K]);
    let route = routing(&control, 1, false)?;
    assert_eq!(route["matches_cpu"], true);
    assert_eq!(route["logit_margin_8_9"], 0.0);
    assert_eq!(route["ninth"], 8);
    for name in [
        "input",
        "attention_hc",
        "attention",
        "attention_residual",
        "moe_hc",
        "down",
        "shared_gate",
        "shared_down",
        "combine",
        "residual",
    ] {
        control.insert(name.into(), vec![0, 0]);
    }
    let mut fast = control.clone();
    fast.get_mut("down").unwrap()[1] = (-0.0_f32).to_bits();
    let mut first = First::default();
    first.observe(0, 0, &fast, &control);
    assert!(first.difference.is_none());
    let metrics = first.observe(0, 1, &fast, &control);
    assert_eq!(metrics["down"]["differing_bits"], 1);
    assert_eq!(metrics["down"]["relative_l2"], 0.0);
    fast.get_mut("ids").unwrap().swap(K, K + 1);
    let metrics = first.observe(1, 1, &fast, &control);
    assert_eq!(metrics["order_changed"], true);
    assert!(first.membership_change.is_none());
    fast.get_mut("ids").unwrap()[K] = 8;
    fast.get_mut("combine").unwrap()[1] = 1.0_f32.to_bits();
    first.observe(2, 1, &fast, &control);
    assert_eq!(first.difference, Some((0, "down")));
    assert_eq!(first.membership_change, Some(2));
    assert_eq!(first.activation_l2_at_least_1pct, Some((2, "combine")));
    Ok(())
}

#[test]
fn cpu_slot_bound_is_strict_without_a_diagnosis() {
    let mut checks = SlotChecks::default();
    let below = f32::from_bits(0.05_f32.to_bits() - 1);
    checks.record((0, 0, 0, 1), below, false);
    checks.record((0, 0, 1, 2), 0.05, true);
    assert_eq!(checks.explained, 1);
    assert_eq!(checks.worst_other, below);
    assert!(checks.unexplained.is_empty());
    checks.record((0, 1, 0, 3), 0.05, false);
    assert_eq!(checks.unexplained, [(0, 1, 0, 3)]);
    assert_eq!(checks.checked, 3);
}

#[test]
fn cpu_slot_permutation_skips_padding() {
    let layer = Layer::from([
        ("ids".into(), vec![4, 3, 4]),
        ("tiles".into(), vec![3, 4, u32::MAX]),
        ("perm".into(), vec![1, u32::MAX, 2, 0, u32::MAX, u32::MAX]),
    ]);
    assert_eq!(permutation(&layer), [3, 0, 2]);
}

// Keep raw vectors in their own JSON lines so summaries can be filtered
// without expanding them. Expert outputs follow the logged top-k slot order.
#[derive(serde::Serialize)]
struct Outputs<'a> {
    event: &'static str,
    layer: usize,
    row: usize,
    arm: &'static str,
    expert_down: Vec<&'a [f32]>,
    combine: &'a [f32],
}

fn packed(layers: &[Layer], row: usize) -> Vec<f32> {
    TARGET_TAPS
        .iter()
        .flat_map(|&tap| {
            let layer = &layers[tap + crate::qwen4_exp::DFLASH_TAP_LAYER_OFFSET];
            values(layer, "attention_hc", row).iter().copied()
        })
        .collect()
}

pub(super) fn compare(
    ckpt: &Qwen4ExpCheckpoint,
    reference: &[Layer],
    free: &[Layer],
    forced: &[Layer],
) -> Diagnostic {
    let mut first = [First::default(), First::default()];
    let mut replay = [First::default(), First::default()];
    let mut checks = SlotChecks::default();
    for (index, ((control, fast), fixed)) in reference.iter().zip(free).zip(forced).enumerate() {
        for name in ["ids", "scores"] {
            assert_eq!(fixed[name], control[name], "forced {name}, layer {index}");
        }
        for row in 0..IDS.len() {
            let gather = routing(control, row, false)?;
            let grouped = routing(fast, row, false)?;
            eprintln!(
                "{}",
                json!({"event": "layer", "layer": index, "row": row,
                "fast_no_coop": gather,
                "fast": grouped,
                "fast_forced": routing(fixed, row, true)?,
                "fast_vs_no_coop": first[row].observe(index, row, fast, control),
                "forced_vs_no_coop": replay[row].observe(index, row, fixed, control),
                "expert_outputs": experts(ckpt, index, row, fast, control, &mut checks)?})
            );
            for (arm, layer) in [
                ("fast_no_coop", control),
                ("fast", fast),
                ("fast_forced", fixed),
            ] {
                let outputs = Outputs {
                    event: "outputs",
                    layer: index,
                    row,
                    arm,
                    expert_down: values(layer, "down", row).chunks_exact(HIDDEN).collect(),
                    combine: values(layer, "combine", row),
                };
                eprintln!("{}", serde_json::to_string(&outputs)?);
            }
            assert!(
                gather["matches_cpu"] == true && grouped["matches_cpu"] == true,
                "top-k contradicts captured logits at layer {index}, row {row}"
            );
        }
    }
    for row in 0..IDS.len() {
        let target = packed(reference, row);
        eprintln!(
            "{}",
            json!({"event": "first", "row": row, "fast_vs_no_coop": first[row],
            "forced_vs_no_coop": replay[row],
            "packed_fast_vs_no_coop": delta(&packed(free, row), &target),
            "packed_forced_vs_no_coop": delta(&packed(forced, row), &target)})
        );
    }
    // Keep the original per-slot and routed bf16_pass results visible even
    // when the rounding diagnosis succeeds. Report all outliers before failing.
    eprintln!(
        "{}",
        json!({"event": "bf16_summary", "bound": BOUND, "slots": checks})
    );
    assert_eq!(checks.checked, free.len() * IDS.len() * K);
    assert!(
        checks.unexplained.is_empty(),
        "unexplained (layer, row, slot, expert): {:?}",
        checks.unexplained
    );
    assert!(
        checks.worst_other < BOUND,
        "non-crossing slot exceeds the frozen bound"
    );
    Ok(())
}
