//! One session per encode-ahead block, with both arms warmed. Direct runs
//! retain one warm and one measured request for trace collection. The timed
//! interval starts at first-token readback and covers 128 further tokens.

use super::super::speculative::{generate_speculative, SpecOptions};
use super::abba::{run, Observation};
use super::{diag_ids, DiagResult, FlashNextSession};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags;
use crate::test_support::abba::{prompt_hash, Arm};
use std::time::Instant;

const DECODE: usize = 128;

#[test]
#[ignore = "real weights: AR decode throughput with SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn qwen4_decode_ar_abba() -> DiagResult {
    measure("qwen4_decode_ar_abba", false)
}

#[test]
#[ignore = "real weights: MTP depth-one throughput with SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn qwen4_decode_mtp1_abba() -> DiagResult {
    measure("qwen4_decode_mtp1_abba", true)
}

fn measure(test: &str, mtp: bool) -> DiagResult {
    let dir =
        crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing Qwen4 weights")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let mut ckpt = Qwen4ExpCheckpoint::open_full(&dir)?;
    if !mtp {
        ckpt.config.mtp_layers = 0;
    }
    let mut s = FlashNextSession::open(
        ckpt,
        ids.len() + DECODE,
        Some(crate::memory_guard::process_memory_guard()),
    )?;
    assert!(s.profiler_mut().is_none() && !runtime_flags::decode_profile_enabled());
    assert!(runtime_flags::qwen4_prefill_fast() && !runtime_flags::qwen4_prefill_profile());
    let external = std::env::var_os("XTASK_PLAN").is_some();
    let arms = if external {
        std::env::var("XTASK_ENCODE_AHEAD_ARMS")
            .ok()
            .map(|s| serde_json::from_str::<[bool; 2]>(&s))
            .transpose()?
    } else {
        None
    };
    let trace = runtime_flags::qwen4_decode_trace();
    if external {
        assert!(!trace, "disable tracing for ABBA");
    }
    let endpoint = format!("decode_resident::flash_next::tests::decode_abba::{test}");
    let mut expected = None;
    run(
        &ids,
        &endpoint,
        usize::from(arms.is_some()),
        false,
        |slot| {
            let ahead = arms.map_or_else(runtime_flags::qwen4_encode_ahead, |settings| {
                settings[usize::from(slot.arm == Arm::B)]
            });
            runtime_flags::with_qwen4_encode_ahead(ahead, || {
                assert_eq!(runtime_flags::qwen4_encode_ahead(), ahead);
                if trace {
                    stderrln!("decode_begin warm={}", slot.warm);
                }
                s.prepared_steps = [0; 2];
                let (tokens, decode, cycles, pairs) = if mtp {
                    let output = generate_speculative(
                        &mut s,
                        &ids,
                        DECODE + 1,
                        1,
                        &[],
                        &SpecOptions::default(),
                    )?;
                    let pairs = output.cycles.iter().filter(|c| c.depth == 1).count();
                    assert!(pairs > 0);
                    assert_eq!(s.prepared_steps, [0, if ahead { pairs } else { 0 }]);
                    (
                        output.tokens,
                        output.decode - output.first_step,
                        output.accepted.len(),
                        pairs,
                    )
                } else {
                    s.begin_prompt(false)?;
                    s.prefill(prefix)?;
                    let mut steps = s.ar_steps(false, false, true);
                    let mut tokens = Vec::with_capacity(DECODE + 1);
                    let mut input = steps.step(last, true)?.argmax as usize;
                    tokens.push(input);
                    let started = Instant::now();
                    for index in 0..DECODE {
                        input = steps.step(input, index + 1 < DECODE)?.argmax as usize;
                        tokens.push(input);
                    }
                    let elapsed = started.elapsed();
                    assert_eq!(s.prepared_steps, [if ahead { DECODE } else { 0 }, 0]);
                    (tokens, elapsed, DECODE, 0)
                };
                if trace {
                    stderrln!(
                        "decode_end warm={} cycles={cycles} pairs={pairs}",
                        slot.warm
                    );
                }
                assert_eq!(tokens.len(), DECODE + 1);
                let hash = prompt_hash(&tokens);
                assert_eq!(expected.get_or_insert_with(|| hash.clone()), &hash);
                let tok_s = DECODE as f64 / decode.as_secs_f64();
                println!(
                    "decode warm={} n={} mtp={mtp} ahead={ahead} tok_s={tok_s:.3} cycles={cycles} ids_sha256={hash}",
                    slot.warm, ids.len()
                );
                Ok(Observation {
                    // NOTE: The v1 wire format calls the scored duration ttft_ns.
                    // These endpoints always score fixed-count decode wall time.
                    elapsed: decode,
                    prefill: None,
                    first: tokens[0] as u32,
                    rows: if super::super::session::prefill_rows() <= 1 {
                        1
                    } else {
                        s.guarded_chunk_rows
                    },
                    reused: s.reused_prefix_tokens,
                    dispatch: serde_json::json!({
                        "decode_tokens": DECODE, "decode_ns": decode.as_nanos(), "tok_s": tok_s,
                        "cycles": cycles, "pairs": pairs, "ids_sha256": hash, "prepared": s.prepared_steps,
                        "encode_ahead": ahead,
                    }),
                })
            })
        },
    )
}
