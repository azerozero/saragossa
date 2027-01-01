//! Matched production prompt partitions, including sparse boundaries.

use super::{
    capture, flags, inputs, install_profile, selected_route, shadow::check_trunk, witness, words,
    DiagResult, FlashNextSession, Qwen4ExpCheckpoint, Result,
};
use crate::decode_resident::flash_next::{
    session::{dflash::ResidentDraft, prefill_rows},
    speculative::{generate_speculative, SpecOptions},
};
use crate::metal_backend::ops::shadow;
use sha2::{Digest, Sha256};
use std::path::Path;

fn routed_prefill(
    session: &mut FlashNextSession,
    prefix: &[usize],
    hash: &mut Sha256,
) -> Result<()> {
    let rows = prefill_rows();
    let chunks: Vec<_> = prefix
        .chunks(rows)
        .map(<[_]>::len)
        .filter(|&n| n > 1)
        .collect();
    let trace = shadow::capture_routes(|| capture(|| session.prefill(prefix)))?;
    assert_eq!(session.guarded_chunk_rows, rows);
    let config = &session.draft_target().config;
    check_trunk(&trace, config, &chunks, true);
    let layers = config.layer_kinds.len();
    let segments = trace
        .output
        .1
        .iter()
        .filter(|p| p.starts_with("moe_seg_offsets "))
        .count();
    let eligible = chunks.iter().filter(|&&n| n >= 1024).count();
    assert_eq!(
        segments,
        if flags::qwen4_prefill_moe_seg() {
            eligible * layers
        } else {
            0
        }
    );
    assert_eq!(trace.words.len(), chunks.len() * layers * 2);
    for (i, (name, data)) in trace.words.iter().enumerate() {
        let n = chunks[i / (2 * layers)];
        let kind = if i % 2 == 0 { "ids" } else { "scores" };
        assert_eq!(name, &format!("op {i} layer {} {kind}", i / 2 % layers));
        assert_eq!(data.len(), n * config.top_k);
        if kind == "ids" {
            assert!(data.iter().all(|&id| (id as usize) < config.experts));
        } else {
            assert!(data.iter().all(|&v| f32::from_bits(v).is_finite()));
        }
        hash.update(name);
        words(hash, data);
    }
    hash.update(format!("{:?}", trace.output.1));
    eprintln!(
        "ops6-routes prefix={} chunks={chunks:?} segments={segments} tensors={}",
        prefix.len(),
        trace.words.len()
    );
    Ok(())
}

fn sparse(dir: &Path) -> Result<[u8; 32]> {
    let checkpoint = Qwen4ExpCheckpoint::open(dir)?;
    assert_eq!(
        (
            checkpoint.native_layers,
            checkpoint.config.layer_kinds.len()
        ),
        (40, 40)
    );
    let mut session =
        FlashNextSession::open(checkpoint, 4110, Some(&crate::MemoryGuard::process()))?;
    session.verify_batched = Some(true);
    let mut hash = Sha256::new();
    for p in [2051, 4100] {
        let prompt = inputs(p);
        session.reset()?;
        routed_prefill(&mut session, &prompt[..p - 1], &mut hash)?;
        // AR and MTP consume exactly the same prefix before the pending token.
        let mut token = prompt[p - 1];
        let mut tokens = Vec::new();
        let mut residuals = Vec::new();
        for _ in 0..5 {
            let ar = session.step(token, true, true)?;
            token = ar.argmax as usize;
            tokens.push(token);
            let mut layers = ar.layers.expect("invariant: requested residuals");
            residuals.push(layers.pop().expect("invariant: full depth"));
            let logits = ar.logits.expect("invariant: requested logits");
            words(&mut hash, bytemuck::cast_slice(&logits));
        }
        let state = session.state_digest()?;
        let rings = session.raw_ring_bits()?;
        words(&mut hash, &state.bits);
        hash.update(format!("{:?}", state.context));
        words(&mut hash, &rings);
        if flags::qwen4_prefill_fast() {
            // Force a real d1 rejection rather than relying on a particular
            // model prediction. The following cycle consumes the correction.
            let drafts = std::cell::RefCell::new(Vec::new());
            let reject = |_: usize, emitted: usize, _: usize, draft: usize| {
                drafts.borrow_mut().push(draft);
                (tokens[emitted + 1] + 1) % 127
            };
            let options = SpecOptions {
                overrides: Some(&reject),
                ..SpecOptions::default()
            };
            let trace = shadow::capture_routes(|| {
                generate_speculative(&mut session, &prompt, 5, 1, &[], &options)
            })?;
            let chunks: Vec<_> = prompt[..p - 1]
                .chunks(prefill_rows())
                .map(<[_]>::len)
                .collect();
            check_trunk(&trace, &session.draft_target().config, &chunks, true);
            assert_eq!(
                trace.verification,
                [(true, 1), (true, 2), (true, 2), (true, 2), (true, 1)]
            );
            for (name, data) in &trace.words {
                hash.update(name);
                words(&mut hash, data);
            }
            let spec = trace.output;
            assert_eq!(drafts.borrow().len(), 3);
            assert_eq!(spec.accepted, [0; 4]);
            assert_eq!(spec.tokens, tokens);
            assert_eq!(spec.residuals.len(), residuals.len());
            for (a, b) in spec.residuals.iter().zip(&residuals) {
                assert_eq!(
                    bytemuck::cast_slice::<_, u32>(a),
                    bytemuck::cast_slice::<_, u32>(b)
                );
            }
            assert!(session.state_digest()? == state);
            assert_eq!(session.raw_ring_bits()?, rings);
            assert_eq!(session.mtp_rows(), Some(p + 3));
            words(&mut hash, &session.mtp_state_digest()?);
            hash.update(bytemuck::cast_slice::<_, u8>(&drafts.into_inner()));
            hash.update(witness(&mut session, &[])?);
        }
    }
    Ok(hash.finalize().into())
}

fn resident(dir: &Path, draft: &Path) -> Result<[u8; 32]> {
    let mut checkpoint = Qwen4ExpCheckpoint::open(dir)?;
    checkpoint.config.mtp_layers = 0;
    let mut session = FlashNextSession::open(checkpoint, 80, Some(&crate::MemoryGuard::process()))?;
    let draft = session.load_dflash_draft(draft, false)?;
    session.enable_dflash_taps(&draft.info.target_layer_ids)?;
    session.set_dflash_readback(false)?;
    session.verify_batched = Some(true);
    let mut resident = ResidentDraft::new(&mut session, &draft)?;
    let trace = shadow::capture_routes(|| {
        session.prefill_dflash_with(&inputs(33), false, &mut |s, n, t| resident.append(s, t, n))
    })?;
    check_trunk(&trace, &session.draft_target().config, &[33], true);
    assert_eq!(resident.context_len(), 33);
    let mut hash = Sha256::new();
    for (name, data) in &trace.words {
        hash.update(name);
        words(&mut hash, data);
    }
    let mut anchor = resident.step(&mut session, 17)?;
    for _ in 0..2 {
        let proposals = resident.propose(&mut session, &draft, anchor, 3)?;
        assert_eq!(proposals.len(), 3);
        let verify = shadow::capture(|| resident.verify(&mut session, anchor, &proposals))?;
        verify.assert_verification(true, 4);
        let (accepted, next) = verify.output;
        assert_eq!(resident.context_len(), session.position());
        hash.update(bytemuck::cast_slice::<_, u8>(&proposals));
        hash.update(bytemuck::cast_slice::<_, u8>(&[anchor, accepted, next]));
        for (_, data) in verify.words {
            words(&mut hash, &data);
        }
        anchor = next;
    }
    hash.update(witness(&mut session, &[])?);
    Ok(hash.finalize().into())
}

#[test]
#[ignore = "real weights: full-depth oQ4e plus MTP and resident DFlash2"]
fn flash_next_ops_composition_real() -> DiagResult {
    install_profile();
    let candidate = selected_route();
    assert!(candidate.linear && candidate.scan);
    assert!(!crate::KernelProfile::for_legacy_executor().qmv_u8_dot4);
    let dir =
        crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing checkpoint")?;
    let draft = flags::qwen4_dflash_dir().ok_or("missing DFlash draft")?;
    let run = || -> Result<_> { Ok((sparse(&dir)?, resident(&dir, &draft)?)) };
    // The digest includes dispatch paths. Match OPS_LINEAR's separate HC up and mix.
    let old = flags::with_qwen4_hc_up_mix(false, || {
        flags::with_qwen4_ops(flags::Qwen4Ops::default(), run)
    })?;
    assert_eq!(old, run()?, "routes, speculative MTP or resident DFlash");
    eprintln!("ops6-composition-ok fast={}", flags::qwen4_prefill_fast());
    Ok(())
}
