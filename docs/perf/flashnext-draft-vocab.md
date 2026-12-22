# Flash-Next draft vocabulary

The frequency table is specific to the 248,320-row Qwen4 tokenizer. It
contains IDs only. The first 64 bytes of `assets/qwen4_draft_vocab.bin`
are SHA-256 digests of `tiktoken.model` and `tokenizer_config.json`, in
that order. The remaining 64,000 little-endian u32 values are in rank order.

## Calibration

The offline CPU builder counted 6,393,565 token occurrences and observed
76,743 distinct IDs before pinning controls. It reads two frozen inputs.

* The Olala v4 pilot's `sources.jsonl` contains 560 records. Exclude the
  56 German books. Tokenize each remaining `text` as one literal segment
  with the Qwen4 tokenizer. Weight the smaller code and French collections
  to offset the larger chat and tool collections.

  | Source | Revision | Records | Weight |
  | --- | --- | ---: | ---: |
  | TheChatArchive/TCA-001 | `9a12c781472cb57aad25e402b2e08fa1738ef476` | 224 | 1 |
  | valiere/ISETrace | `0b600c61c877b9acdc090a54aed55ec40570ce85` | 112 | 1 |
  | kenhktsui/github-code-permissive-sample | `44833802801267f90fad0a159c21f77bdc360350` | 112 | 3 |
  | PleIAs/French-PD-Books | `21abfb3f646a0f1846175c63709913a51abc9bcb` | 56 | 2 |

* The DF00 calibration split contains 27 Qwen4 ID lists. It covers code
  (SQLite 3.50.4), prose and mathematics (Project Gutenberg and Kanripo)
  in English, French and Chinese at 512, 4,096 and 32,768 tokens.
  Count each list once, weighting Chinese math and prose by 16, other
  math by 8 and the remaining lists by 1. This increases the influence
  of underrepresented domains. The Chinese material includes classical
  texts, so modern conversational Chinese coverage needs separate review.
  The optimization and final splits and the nine evaluation prompts are
  excluded.

All 276 reserved slots come first, including EOS and chat controls.
Order observed ordinary tokens by decreasing weighted frequency, then
increasing global ID. Take nested prefixes of 16,000, 32,000 or 64,000
and sort each prefix by global ID for the physical row order. The builder
fails if it would need unseen ordinary tokens.

The input SHA-256 is `c0e48c6b2db1a0339403b6f07115dcda4146d7ff979cf56190a0e7698e6838c7`
over the raw JSONL followed by the raw calibration files in loop order.
The ranking SHA-256 is `930f84a43e22666f510b9566b22fd8510e81538adbca8c88eba6b7873610ed76`.
The original snapshots are external. To reproduce from those snapshots,
set `RVOCAB_TOKENIZER` to the tokenizer directory, `RVOCAB_SOURCES` to the
JSONL file, `RVOCAB_CALIBRATION` to the directory of
`calibration-{domain}-{lang}-{length}.ids` files and `RVOCAB_OUT` to a
new output path. The tokenizer files suffice for this CPU test.

```sh
cargo test --no-default-features --lib qwen4_generation::draft_vocab::tests::rebuild_ranking -- --exact --ignored --nocapture
```

## Real-checkpoint diagnostics

The ignored `metal,devtools` library tests under
`decode_resident::flash_next::dflash::tests::rvocab` require
`SARAGOSSA_QWEN4EXP_DIR` with MTP and tokenizer files,
`SARAGOSSA_QWEN4_DFLASH_DIR` with the compatible DFlash2 draft and
`SARAGOSSA_QWEN4_PREFILL_ROWS=16`. Use the exact prefill and verification
settings and disable global profiling.

1. `qwen4_draft_gpu_timing` warms each mode, then reports Metal timestamps
   per completed cycle. MTP measures the encoder containing both projection
   and argmax. DFlash measures the entire GPU proposal command for fixed
   eight and adaptive verification. Host selection is outside the command.
2. `qwen4_draft_vocab_acceptance` compares full, 64k, 32k and 16k on nine
   independent domain/language prompts. It checks all 128 generated IDs
   against greedy AR. The mask is applied to full logits before MTP argmax
   or DFlash top-16 and the adaptive selector. The extra projection and
   host reads make these runs unsuitable for throughput comparisons.

`accepted_drafts_per_cycle` excludes the anchor. `tokens_per_cycle` adds
one for the anchor, matching the engine's acceptance length. The final
unconsumed token is outside the cycle totals.

## Optional compact head

Set `SARAGOSSA_QWEN4_DRAFT_VOCAB=64000` or `32000` before opening the
session. The aliases `64k` and `32k` work too. Leave the flag unset or set
it to zero to keep the full head silently. Unsupported values, including
`16k`, produce a warning and keep the full head. The same fallback applies
if the tokenizer digest differs, EOS falls outside the requested subset
or the head lacks the required layout of 2,048 inputs, 248,320 outputs,
six-bit codes and groups of 64. Each session remembers the decision.

At load time the engine copies the selected packed rows, BF16 scales and
BF16 biases directly into shared Metal buffers. One session owns at most
one compact head. MTP uses GPU argmax and DFlash uses GPU top-16 on these
rows. The existing readback maps local indices to global IDs before the
next MTP step or the DFlash selector. Prompt processing, target verification
and AR keep the original projection.

| Rows | Packed bytes | BF16 planes | ID map | Total before alignment |
| ---: | ---: | ---: | ---: | ---: |
| 64,000 | 98,304,000 | 8,192,000 | 256,000 | 106,752,000 |
| 32,000 | 49,152,000 | 4,096,000 | 128,000 | 53,376,000 |

The memory guard checks the requested allocation before gathering. Loading
fails if the allocated Metal buffers and ID map exceed 110,000,000 bytes.

Run `qwen4_draft_vocab_identity_abba` once per K with the same checkpoints
as the diagnostics. Use `SARAGOSSA_QWEN4_PREFILL_ROWS=16`, set
`SARAGOSSA_QWEN4_PREFILL_FAST`, `SARAGOSSA_QWEN4_PREFILL_COOP`,
`SARAGOSSA_QWEN4_QSA_DENSE_STEEL` and `SARAGOSSA_RUST_QMV_U8_DOT4` to
zero, and leave the profilers off. Run A and B diagnostics with the
vocabulary flag unset.

Each case first masks the full projection before selection, outside the
timed runs. It then warms the full and compact arms and runs full, compact,
compact, full on the same session with fresh history. Every compact run
must use a compact proposal and match the masked run's cycle count and
accepted draft count exactly. Every run checks all 128 IDs against AR.
The rate measures the 127 tokens after the first
target prediction. The reported ratio is compact throughput divided by
full throughput across the two runs per arm. The matrix uses one short
prompt per domain and language. Longer contexts and repeated blocks are
needed to make a deployment decision.

### Measurements (22 Dec 2026, one ABBA block per case)

Nine cases (code, prose and math in English, French and Chinese), 128
generated tokens, oQ4e target. All runs matched AR and the masked
oracle's cycle and accepted counts.

| K | Mode | Median ratio | Range | Cases below 0.98 |
| ---: | --- | ---: | --- | --- |
| 64,000 | MTP d1 | 1.021 | 0.970–1.050 | prose-zh |
| 64,000 | MTP d2 | 1.031 | 0.948–1.056 | code-fr, prose-zh |
| 64,000 | DFlash adaptive | 1.092 | 0.944–1.126 | code-fr, math-zh |
| 32,000 | MTP d1 | 1.010 | 0.958–1.047 | code-fr, prose-zh |
| 32,000 | MTP d2 | 1.023 | 0.899–1.056 | code-fr, prose-zh |
| 32,000 | DFlash adaptive | 1.046 | 0.889–1.123 | code-fr, code-zh, math-zh |

64k beats 32k in every mode. The MTP draft head costs 0.74 ms per d1
cycle and 1.43 ms per d2 cycle; the DFlash proposal costs 4.4 ms of a
24–33 ms cycle. The flag stays opt-in: some domains lose more than 2%,
where acceptance falls because the target picks tokens outside the
subset.
