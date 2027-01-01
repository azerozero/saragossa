use super::*;
use crate::decode_resident::flash_next::tests::{check_child, flag_child};

#[test]
fn qwen4_default_kernels_and_controls() {
    use crate::runtime_flags::{self as flags, metal_flags};
    const CHILD: &str = "SARAGOSSA_TEST_QWEN4_DEFAULTS_CHILD";
    const SWITCHES: [&str; 7] = [
        "SARAGOSSA_QWEN4_QSA_ONEPASS",
        "SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED",
        "SARAGOSSA_QWEN4_PREFILL_MOE_SEG",
        "SARAGOSSA_QWEN4_QSA_INDEXED_AR",
        "SARAGOSSA_RUST_MOE_SHARED_U8",
        "SARAGOSSA_QWEN4_HC_BOUNDARY",
        "SARAGOSSA_QWEN4_MOE_DECODE",
    ];
    if let Ok(mode) = std::env::var(CHILD) {
        let preset = (mode == "exact").then_some("exact");
        let resolved = flags::Resolved::resolve(preset, &[]).expect("invariant: valid preset");
        assert!(resolved.install());
        let fast = !matches!(mode.as_str(), "E" | "exact");
        assert_eq!(flags::qwen4_prefill_fast(), fast);
        assert_eq!(
            flags::qwen4_qsa_bf16_kv_enabled(),
            flags::qwen4_qsa_onepass_enabled() && mode != "nomirror"
        );
        assert_eq!(flags::with_dn_ba_nax(true, flags::qwen4_dn_ba_nax), fast);
        assert_eq!(flags::qwen4_dn_ba_nax(), mode == "ba");
        let (gemm, explicit) = match mode.as_str() {
            "A" => (None, Some(false)),
            "on" => (Some(flags::DnU8Gemm::Simd4x1), Some(true)),
            "2X2" => (Some(flags::DnU8Gemm::Simd2x2), Some(true)),
            "E" | "exact" => (None, None),
            _ => (Some(flags::DnU8Gemm::Simd2x2), None),
        };
        assert_eq!(flags::qwen4_dn_u8_gemm(), gemm);
        assert_eq!(flags::qwen4_dn_u8_gemm_override(), explicit);
        flags::with_dn_u8_gemm(None, || assert_eq!(flags::qwen4_dn_u8_gemm(), None));
        assert_eq!(flags::qwen4_dn_u8_gemm(), gemm);
        assert_eq!(prefill_rows(), if fast { 2048 } else { 1024 });
        assert_eq!(prefill_coop_enabled(fast), fast);
        assert_eq!(flags::qwen4_moe_seg_variant(), flags::MoeSegVariant::Bm32);
        assert!(!flags::qwen4_hc_decode_fusion());
        assert!(metal_flags::fused_shared_gate_up_enabled());
        let [scan, prework] = flags::qwen4_dn_requested();
        assert!(!prework);
        // Reading the global switch for another executor first must not pin
        // the Flash-Next default. Only explicit F opts both executors in.
        assert_eq!(metal_flags::moe_shared_u8_enabled(false), mode == "F");
        let actual = [
            flags::qwen4_qsa_onepass_enabled(),
            scan,
            flags::qwen4_prefill_moe_seg(),
            flags::qwen4_qsa_indexed_ar(),
            metal_flags::moe_shared_u8_enabled(true),
            flags::qwen4_hc_boundary(),
            flags::qwen4_moe_decode(true),
        ];
        // A missing library or an incompatible checkpoint bypasses the
        // folded encoder unless the caller explicitly requested diagnostics.
        assert_eq!(flags::qwen4_moe_decode(false), mode == "F");
        let all_off = matches!(mode.as_str(), "A" | "E" | "exact");
        assert_eq!(actual, SWITCHES.map(|name| !all_off && mode != name));
        // Only implicit defaults may fall back on a kernel build failure.
        let overrides = [
            flags::qwen4_qsa_onepass_override(),
            flags::qwen4_dn_pipelined_override(),
            flags::qwen4_hc_boundary_override(),
            flags::qwen4_moe_decode_override(),
        ];
        match mode.as_str() {
            "default" => assert_eq!(overrides, [None; 4]),
            "F" => assert_eq!(overrides, [Some(true); 4]),
            "A" | "E" | "exact" => assert_eq!(overrides, [Some(false); 4]),
            _ => {}
        }
        return;
    }
    let arms = [
        "default", "F", "A", "E", "exact", "mirror", "nomirror", "ba", "on", "2X2",
    ];
    for mode in arms.into_iter().chain(SWITCHES) {
        let mut command = flag_child(module_path!(), "qwen4_default_kernels_and_controls");
        if matches!(mode, "mirror" | "exact" | "SARAGOSSA_QWEN4_QSA_ONEPASS") {
            command.env("SARAGOSSA_QWEN4_QSA_BF16_KV", "1");
        }
        if mode == "nomirror" {
            command.env("SARAGOSSA_QWEN4_QSA_BF16_KV", "0");
        }
        if matches!(mode, "ba" | "E" | "exact") {
            command.env("SARAGOSSA_QWEN4_PREFILL_DN_BA_NAX", "1");
        }
        if matches!(mode, "on" | "2X2") {
            command.env(flags::DN_U8_GEMM, mode);
        } else if mode == "A" {
            command.env(flags::DN_U8_GEMM, "0");
        }
        if matches!(mode, "F" | "A" | "E") {
            for name in SWITCHES {
                command.env(name, if mode == "F" { "1" } else { "0" });
            }
            let (fast, rows) = match mode {
                "E" => ("0", "1024"),
                _ => ("1", "2048"),
            };
            command.env("SARAGOSSA_QWEN4_PREFILL_FAST", fast);
            command.env("SARAGOSSA_QWEN4_PREFILL_ROWS", rows);
            if mode == "F" {
                command.env("SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT", "bm32");
            }
        } else if SWITCHES.contains(&mode) {
            command.env(mode, "0");
        }
        check_child(&mut command, CHILD, mode);
    }
}

#[test]
fn coop_overrides_win_over_fast() {
    const CHILD: &str = "SARAGOSSA_TEST_PREFILL_COOP_CHILD";
    if let Ok(mode) = std::env::var(CHILD) {
        let sets = if mode == "set" {
            vec!["acceleration.qwen4_prefill_coop=false".into()]
        } else {
            Vec::new()
        };
        let resolved =
            crate::runtime_flags::Resolved::resolve((mode != "unset").then_some("fast"), &sets)
                .expect("invariant: valid profile");
        assert!(resolved.install());
        for fast in [false, true] {
            let expected = if mode == "unset" {
                fast
            } else {
                mode == "preset"
            };
            assert_eq!(prefill_coop_enabled(fast), expected, "{mode}, fast={fast}");
        }
        if matches!(mode.as_str(), "set" | "env") {
            assert!(crate::runtime_flags::qwen4_prefill_fast());
            assert!(resolved
                .report()
                .contains("acceleration.qwen4_prefill_coop = false"));
        }
        return;
    }
    for mode in ["unset", "preset", "set", "env"] {
        let mut command = flag_child(module_path!(), "coop_overrides_win_over_fast");
        if mode == "env" {
            command.env("SARAGOSSA_QWEN4_PREFILL_COOP", "0");
        } else if mode == "set" {
            command.env("SARAGOSSA_QWEN4_PREFILL_COOP", "1");
        }
        check_child(&mut command, CHILD, mode);
    }
}

#[test]
fn fast_projection_policy_keeps_flag_off_decode_and_verify_exact() {
    for enabled in [false, true] {
        crate::runtime_flags::with_qwen4_prefill_fast(enabled, || {
            for rows in [1, 2, 17, 33, 1024] {
                assert!(!fast_prefill_projections(rows, true));
                assert_eq!(fast_prefill_projections(rows, false), enabled && rows >= 2);
            }
        });
    }
}

/// The default chunk must reach the exact NA: at 16 rows (below its
/// 32-row minimum) #451 made `b` the default without it ever running.
#[test]
fn default_prefill_rows_reach_the_exact_na() {
    const {
        assert!(DEFAULT_PREFILL_ROWS >= crate::metal_backend::NA_EXACT_MIN_BATCH);
    }
}

/// Compare each chunk layout with itself because changing the row count can
/// switch GEMM kernels. Only the single-chunk oracle never reuses a full
/// chunk's storage for a shorter tail.
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_prefill_scratch_reuse_matches_cold_rows_bitwise() -> Result<()> {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;

    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or_else(|| InferError::Config("SARAGOSSA_QWEN4EXP_DIR is required".into()))?;
    for fast in [false, true] {
        crate::runtime_flags::with_qwen4_prefill_fast(fast, || -> Result<()> {
            let open = || {
                let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
                ckpt.config.mtp_layers = 0;
                FlashNextSession::open(ckpt, 40, Some(crate::memory_guard::process_memory_guard()))
            };
            let prompt: Vec<_> = (1..=35).collect();
            let run = |session: &mut FlashNextSession, rows| -> Result<_> {
                session.reset()?;
                session.prefill_with_rows(&prompt, rows)?;
                assert_eq!(session.guarded_chunk_rows, rows);
                let state = session.state_digest()?;
                let step = session.step(36, true, true)?;
                let logits: Vec<_> = step
                    .logits
                    .expect("invariant: requested logits")
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                Ok((
                    state,
                    step.routing.expect("invariant: requested routes"),
                    logits,
                ))
            };
            // Drop the cold session before loading another copy of the weights.
            let single = run(&mut open()?, prompt.len())?;
            let mut session = open()?;
            let ragged = run(&mut session, 32)?;
            let initial = session.prefill_scratch.allocations();
            assert!(initial > 0);
            session.reset()?;
            session.prefill_with_rows(&[37; 40], 40)?;
            assert_eq!(session.guarded_chunk_rows, 40);
            let grown = session.prefill_scratch.allocations();
            assert!(grown > initial);
            let cached = session
                .prefill_buffers
                .as_ref()
                .expect("invariant: completed prefill");
            assert_eq!(cached.allocated_bytes(), session.prefill_buffer_bytes(40));
            assert_eq!(cached.ple_bytes[0].len(), if fast { 0 } else { 40 });
            let retained = cached.h[0].clone();
            let warm_bytes = session.row_prefill_bytes(32, prompt.len())?;
            let cached = session.prefill_buffers.take();
            assert_eq!(
                session.row_prefill_bytes(32, prompt.len())?,
                warm_bytes + session.prefill_buffer_bytes(32),
            );
            session.prefill_buffers = cached;
            for (rows, cold) in [(32, ragged), (prompt.len(), single)] {
                let warm = run(&mut session, rows)?;
                assert_eq!(session.prefill_scratch.allocations(), grown);
                let buffers = session
                    .prefill_buffers
                    .as_ref()
                    .expect("invariant: warm prefill");
                assert_eq!(
                    crate::metal_backend::allocation_identity(&buffers.h[0]),
                    crate::metal_backend::allocation_identity(&retained),
                );
                assert!(
                    cold.0 == warm.0,
                    "prefill state differs, fast={fast}, rows={rows}"
                );
                assert_eq!(
                    cold.1, warm.1,
                    "next-token routes differ, fast={fast}, rows={rows}"
                );
                assert!(
                    cold.2 == warm.2,
                    "next-token logits differ, fast={fast}, rows={rows}"
                );
            }
            drop(retained);
            assert_eq!(session.prefix_bytes(), 0);
            assert!(session.has_evictable_cache());
            let bytes = session.prefill_buffer_bytes(40) as usize;
            assert_eq!(session.evict_prefix(), Some(bytes));
            assert!(!session.has_evictable_cache());
            // Catch a fallback to exact keys in either encoder even when the
            // other one still grows and reuses the session pool.
            let storage = crate::runtime_flags::metal_flags::scratch_resource_options();
            let c = &session.ckpt.config;
            for (role, width) in [
                ("linear_attn_rows_gated", session.linear_dims.value_dim),
                ("moe_shared_rows_indices", c.top_k),
                ("moe_shared_rows_down", c.top_k * c.hidden),
            ] {
                assert_eq!(
                    session.prefill_scratch.capacity_bytes(role, storage),
                    (40 * width * 4) as u64,
                    "{role}, fast={fast}"
                );
            }
            // A single fallback layer needs the gather buffers for the session.
            let uses_gather = !prefill_coop_enabled(fast)
                || session
                    .weights
                    .layers
                    .iter()
                    .any(|layer| !session.executor.shared_rows_coop_ready(&layer.moe));
            for role in [
                "moe_shared_rows_gate",
                "moe_shared_rows_up",
                "moe_shared_rows_hidden",
            ] {
                assert_eq!(
                    session.prefill_scratch.capacity_bytes(role, storage) > 0,
                    uses_gather,
                    "{role}, fast={fast}"
                );
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Exercises checkpoint-backed staging and the production chunk/replay loop.
/// Run explicitly for both E4M3 and affine n-gram checkpoints. Missing weights,
/// Metal, pipeline compilation and execution errors all fail on Apple Silicon.
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR (E4M3 or affine n-grams)"]
fn fast_staging_context_and_replay_tail_match_explicit_replay() -> Result<()> {
    use crate::metal_backend::read_u32_buffer;
    use crate::qwen4_exp::ngram::ngram_ids;
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    use crate::runtime_flags::with_qwen4_prefill_fast;

    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or_else(|| {
        InferError::Config("SARAGOSSA_QWEN4EXP_DIR is required for the staging oracle".into())
    })?;
    with_qwen4_prefill_fast(true, || -> Result<()> {
        const ROWS: usize = 4;
        let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
        ckpt.config.mtp_layers = 0;
        let eos = ckpt.config.eos as usize;
        assert!(ckpt.config.vocab > 16 && eos < ckpt.config.vocab);
        // Three chunks reuse slot 0; EOS occurs at and inside chunk boundaries.
        // The last token must be staged by replay using the committed context.
        let warmup = [1, 2];
        let tokens = [3, 4, 5, eos, 6, eos, 7, 8, 9, 10, 11, 12, 13];
        let (tail, prefix) = tokens.split_last().expect("invariant: nonempty prompt");
        let mut session = FlashNextSession::open(
            ckpt,
            warmup.len() + tokens.len() + 1,
            Some(&crate::MemoryGuard::process()),
        )?;
        assert!(session.kernels.fast_prefill().is_err());
        // FAST being enabled must not compile its pipelines for a one-row replay.
        for token in warmup {
            session.prefill_with_rows(&[token], ROWS)?;
        }
        assert!(session.kernels.fast_prefill().is_err());
        let base = session.checkpoint(None)?;
        with_qwen4_prefill_fast(false, || session.prefill_with_rows(&tokens[..ROWS], ROWS))?;
        assert!(session.kernels.fast_prefill().is_err());
        session.restore(&base)?;

        let mut expected_context = session.ple_state.context.clone();
        {
            let c = &session.ckpt.config;
            let p = &session.ckpt.ngram_params;
            let heads = (c.ngram_size - 1) * c.heads_per_ngram;
            let history: Vec<u64> = warmup
                .iter()
                .chain(&tokens)
                .map(|&token| token as u64)
                .collect();
            let ids = ngram_ids(
                &history,
                eos as u64,
                c.ngram_size,
                c.heads_per_ngram,
                &p.multipliers,
                &p.vocab_sizes,
                &p.offsets,
            );
            let input_bytes = session.ple_state.bytes.length();
            assert!(input_bytes.is_multiple_of(4));
            let words = (input_bytes / 4) as usize;
            let mut buffers = session.row_buffers(ROWS);
            buffers.ple = Some(PleRowsScratch::new(
                &session.executor,
                ROWS,
                session.hc_dims,
                c.ple_dim,
                input_bytes,
            ));
            let scalar = session
                .executor
                .device()
                .new_buffer(input_bytes, MTLResourceOptions::StorageModeShared);
            let mut staged_context = expected_context.clone();
            for (chunk, chunk_tokens) in prefix.chunks(ROWS).enumerate() {
                let slot = chunk % 2;
                let mut contexts = Vec::new();
                #[cfg(feature = "devtools")]
                let _trace = crate::runtime_flags::pairwise::Guard::set(Default::default(), true)?;
                // This selects stage_rows_batch, including its E4M3/affine branch.
                session.stage_chunk::<crate::metal_backend::observer::Active>(
                    &buffers,
                    slot,
                    chunk_tokens,
                    &mut staged_context,
                    Some(&mut contexts),
                )?;
                #[cfg(feature = "devtools")]
                {
                    let bytes =
                        chunk_tokens.len() as u64 * (input_bytes + (c.hc_width() * 4) as u64);
                    assert_eq!(crate::runtime_flags::pairwise::io(), [0, 0, 2, bytes]);
                }
                assert_eq!(contexts.len(), chunk_tokens.len());
                let mut expected_words = Vec::new();
                for (row, &token) in chunk_tokens.iter().enumerate() {
                    let offset = (warmup.len() + chunk * ROWS + row) * heads;
                    let want_ids = &ids[offset..offset + heads];
                    let got_ids = expected_context.step(
                        token as u64,
                        c.heads_per_ngram,
                        &p.multipliers,
                        &p.vocab_sizes,
                        &p.offsets,
                    );
                    assert_eq!(got_ids, want_ids);
                    assert_eq!(contexts[row], expected_context);
                    stage_rows::<crate::metal_backend::observer::Active>(
                        &session.ckpt,
                        want_ids,
                        &scalar,
                    )?;
                    expected_words.extend(read_u32_buffer(&scalar, words)?);
                }
                let staged = &buffers.ple.as_ref().expect("invariant: FAST scratch").input[slot];
                assert_eq!(
                    read_u32_buffer(staged, chunk_tokens.len() * words)?,
                    expected_words,
                    "chunk {chunk}, slot {slot}: batched staging differs from scalar reads"
                );
                assert_eq!(staged_context, expected_context);
            }
            assert_eq!(session.position, warmup.len());
            assert_eq!(session.ple_state.context, base.ple_context);
        }
        let before_tail_context = expected_context.clone();
        let c = &session.ckpt.config;
        let p = &session.ckpt.ngram_params;
        expected_context.step(
            *tail as u64,
            c.heads_per_ngram,
            &p.multipliers,
            &p.vocab_sizes,
            &p.offsets,
        );

        session.prefill_with_rows(&tokens, ROWS)?;
        assert_eq!(session.guarded_chunk_rows, ROWS);
        assert!(session.kernels.fast_prefill().is_ok());
        assert_eq!(session.position, warmup.len() + tokens.len());
        assert_eq!(session.ple_state.step, session.position);
        assert_eq!(session.ple_state.context, expected_context);
        let automatic = session.state_digest()?;
        let automatic_logits = session
            .step(14, true, false)?
            .logits
            .expect("invariant: logits");

        session.restore(&base)?;
        session.prefill_with_rows(prefix, ROWS)?;
        assert_eq!(session.guarded_chunk_rows, ROWS);
        assert_eq!(session.ple_state.context, before_tail_context);
        let before_tail = session.state_digest()?;
        session.replay(*tail)?;
        assert_eq!(session.state_digest()?, automatic);
        let explicit_logits = session
            .step(14, true, false)?
            .logits
            .expect("invariant: logits");
        assert_eq!(
            automatic_logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            explicit_logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );

        // Only replay consumes this hook. The full chunks must commit before
        // the one-token tail fails, leaving the exact pre-tail state intact.
        session.restore(&base)?;
        session.fail_next_ngram_read = true;
        let error = session
            .prefill_with_rows(&tokens, ROWS)
            .expect_err("the one-token tail must use replay");
        assert!(error.to_string().contains("n-gram read failure (injected)"));
        assert!(session.prefill_buffers.is_none());
        assert!(!session.fail_next_ngram_read);
        assert_eq!(session.position, warmup.len() + prefix.len());
        assert_eq!(session.ple_state.step, session.position);
        assert_eq!(session.state_digest()?, before_tail);
        session.replay(*tail)?;
        assert_eq!(session.state_digest()?, automatic);
        Ok(())
    })
}
