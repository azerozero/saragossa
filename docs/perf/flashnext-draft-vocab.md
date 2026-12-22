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
