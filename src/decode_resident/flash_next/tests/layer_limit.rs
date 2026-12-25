//! Truncated Flash-Next trunk against the f32 reference and exact Metal replay.

use super::{finite_relative_error, DiagResult, FlashNextSession};
use crate::qwen4_exp::Qwen4ExpReference;
use crate::qwen_loader::qwen4_exp::{fixture::resident_fixture, Qwen4ExpCheckpoint};
use crate::runtime_flags::{with_dev_layer_limit, with_qwen4_prefill_fast};

#[test]
#[ignore = "Metal on a synthetic four-layer Flash-Next checkpoint"]
fn qwen4_layer_limit_matches_cpu_and_exact_replay() -> DiagResult {
    let dst = tempfile::tempdir()?;
    resident_fixture(dst.path(), false, 4)?;
    with_dev_layer_limit("3", || {
        with_qwen4_prefill_fast(false, || {
            crate::metal_backend::with_na_exact_variant(None, || {
                super::super::qsa_rows::with_qsa_dense_steel(false, || check_prefix(dst.path()))
            })
        })
    })
}

fn check_prefix(dir: &std::path::Path) -> DiagResult {
    let ids = [1, 2, 3, 4, 8, 9];
    let checkpoint = Qwen4ExpCheckpoint::open(dir)?;
    assert_eq!(checkpoint.native_layers, 4);
    assert_eq!(checkpoint.config.layer_kinds.len(), 3);
    let cpu = Qwen4ExpReference::new(checkpoint);
    let mut hidden = cpu.embed(&ids)?;
    let mut layers = Vec::new();
    for index in 0..3 {
        hidden = cpu.layer(index, &hidden, &ids)?.hidden;
        layers.push(hidden.clone());
    }
    let logits = cpu.forward_logits(&ids)?;
    let config = &cpu.checkpoint().config;
    let width = config.hc_width();
    let mut session = FlashNextSession::open(Qwen4ExpCheckpoint::open(dir)?, ids.len(), None)?;
    let mut expected = Vec::new();
    for (row, &id) in ids.iter().enumerate() {
        let output = session.step(id, true, true)?;
        let residuals = output.layers.ok_or("missing residuals")?;
        assert_eq!(residuals.len(), layers.len());
        for (index, (got, layer)) in residuals.iter().zip(&layers).enumerate() {
            let want = &layer.data()[row * width..(row + 1) * width];
            let error = finite_relative_error(got, want);
            assert!(
                error <= 1e-3,
                "row {row} layer {index} relative error {error}"
            );
        }
        let got = output.logits.ok_or("missing logits")?;
        let want = &logits.data()[row * config.vocab..(row + 1) * config.vocab];
        let error = finite_relative_error(&got, want);
        assert!(error <= 1e-3, "row {row} logits relative error {error}");
        assert_eq!(output.argmax as usize, crate::argmax(want)?, "row {row}");
        expected.push(got);
    }
    let replay = session.state_digest()?;
    session.reset()?;
    session.prefill_with_rows(&ids[..4], 2)?;
    for (&token, want) in ids[4..].iter().zip(&expected[4..]) {
        let got = session
            .step(token, true, false)?
            .logits
            .ok_or("missing logits")?;
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(&got),
            bytemuck::cast_slice::<f32, u32>(want)
        );
    }
    assert!(
        session.state_digest()? == replay,
        "truncated prefill changed recurrent, KV or PLE state"
    );
    Ok(())
}
