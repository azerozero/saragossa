//! Repeat the failing tuple with the original trace and no extra GPU barriers.

use super::*;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn digest(data: &[u32]) -> String {
    hex(&Sha256::digest(bytemuck::cast_slice(data)))
}

#[test]
#[ignore = "real weights: full-depth oQ4e plus MTP, SARAGOSSA_QWEN4EXP_DIR"]
fn flash_next_det8() -> DiagResult {
    install_profile();
    assert_eq!(flags::qwen4_ops(), flags::Qwen4Ops::default());
    assert!(flags::qwen4_prefill_fast() && !metal_flags::metal_fast_math_enabled());
    let dir =
        crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing checkpoint")?;
    let mut runs = Vec::new();
    let mut raw = Vec::new();
    for pass in 0..2 {
        let checkpoint = Qwen4ExpCheckpoint::open(&dir)?;
        assert_eq!(
            (
                checkpoint.native_layers,
                checkpoint.config.layer_kinds.len()
            ),
            (40, 40)
        );
        let mut session =
            FlashNextSession::open(checkpoint, 4102, Some(&crate::MemoryGuard::process()))?;
        for len in [1, 2] {
            session.reset()?;
            replay(&mut session, len, len, true)?;
        }
        session.reset()?;
        let ((_, layers), paths) = capture(|| {
            row_trace::capture(Capture::Free, || session.prefill_with_rows(&inputs(8), 8))
        })?;
        assert_eq!(session.guarded_chunk_rows, 8);
        assert_eq!(layers.len(), 40);
        assert_eq!(
            paths
                .iter()
                .filter(|p| p.starts_with("moe_g_perm "))
                .count(),
            40
        );
        DISPATCHES.take();
        let (values, next) = capture(|| witness(&mut session, &[]))?;
        let hc = DISPATCHES.take();
        let mut original = Sha256::new();
        let mut stable = Sha256::new();
        let mut tensors = Vec::new();
        let mut orders = Vec::new();
        for (index, mut layer) in layers.into_iter().enumerate() {
            let order = digest(&layer["perm"]);
            eprintln!("det8 pass={pass} layer={index} raw_perm={order}");
            orders.push(order);
            for (name, data) in &layer {
                original.update(name);
                words(&mut original, data);
            }
            slots::canonicalize(&mut layer);
            for (name, data) in &layer {
                stable.update(name);
                words(&mut stable, data);
            }
            // Follow encoding order, independent of BTreeMap key order.
            for name in [
                "input",
                "attention_hc",
                "attention",
                "attention_residual",
                "moe_hc",
                "logits",
                "ids",
                "scores",
                "tiles",
                "perm",
                "down",
                "shared_gate",
                "shared_down",
                "combine",
                "residual",
            ] {
                let data = layer
                    .remove(name)
                    .expect("invariant: grouped witness tensor");
                let hash = digest(&data);
                eprintln!(
                    "det8 pass={pass} layer={index} op={name} words={} sha={hash}",
                    data.len()
                );
                tensors.push((index, name, data.len(), hash));
            }
            assert!(layer.is_empty(), "unreported tensor");
        }
        for (kind, mut hash) in [("raw", original), ("validated", stable)] {
            hash.update(&values);
            hash.update(format!("{paths:?}{next:?}{hc:?}"));
            eprintln!(
                "det8 pass={pass} {kind} trunk 8 8 {}",
                hex(&hash.finalize())
            );
        }
        eprintln!("det8 pass={pass} continuation={values} hc={hc:?}");
        raw.push(orders);
        runs.push((tensors, values, paths, next, hc));
    }
    let changed = raw[0].iter().zip(&raw[1]).position(|(a, b)| a != b);
    eprintln!("det8 first raw permutation difference={changed:?}");
    let [a, b] = &runs[..] else { unreachable!() };
    assert_eq!(a.0.len(), b.0.len());
    for (left, right) in a.0.iter().zip(&b.0) {
        assert_eq!(left, right, "first divergent layer and operation");
    }
    assert_eq!(a.1, b.1, "state or continuation");
    assert_eq!(a.2, b.2, "prefill paths");
    assert_eq!(a.3, b.3, "decode paths");
    assert_eq!(a.4, b.4, "HC dispatches");
    eprintln!("ops6-det8-ok layers=40");
    Ok(())
}
