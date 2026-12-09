# NAX causal prefill attention d128/d256

Prefill without sinks accepts any positive integer GQA ratio
(`q_heads % kv_heads == 0`) in d128 and d256. The full block uses NAX beyond
256 queries; a chunk with a prefix also accepts a short tail. Windows remain
out of scope. The d128 specialization sets 301=true, 302=false and 305=false,
with no sinks buffer. Its grid stays `(NQ, H)`: the `NAX_GRID` flag only
concerns the d256 dsplit.

The naive kernels remain available. `SARAGOSSA_RUST_PREFILL_ATTN_NAX=0`
falls back to naive in d128 and to Steel f32 in d256.
`SARAGOSSA_RUST_PREFILL_ATTN_STEEL_D256=0` disables both dimensions despite
its historical name. If no suitable pipeline is available, chunking is
disabled and the full block falls back to its naive path.
`SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0` disables chunking only.
The bf16 KV mirror and storage check the reader of each layer.

## Oracles

The threshold is that of the existing d256 NAX, **1e-3**, with no relaxation.
The inputs of the three references are rounded to bf16, as in the existing NAX
oracles, to isolate the accumulation and the rounding of the probabilities.
The naive kernel is compared to NAX over the whole output, and both are
compared to the CPU on selected rows, including the tile boundaries and the
last row. Non-finite values fail explicitly.

- Short: d128 32/8, 32/4, 64/8, 15/5, 7/1 and 3/3 at 257 tokens; d256
  32/8, 32/4 and 64/8 at 319 tokens.
- Long: d128 and d256, 32/8, 32/4, 64/8, lengths 273, 1069, 2049, 4097,
  8191 and 8192. One run per case, with no benchmark repetitions.
- Chunks: tails 1/31/32/33/63/64/65, unaligned prefixes, KV capacity larger
  than the valid rows, bf16 mirror bit-identical to the reconversion.
- Resident integration: chunks 367/367/366, extensions, last row alone and KV
  stored in bf16, with the existing assertions unchanged.
- Fallback: d128 pipeline absent and each of the two kill-switches.

From the repository root, set `GPU_LOCK` to **the lock shared with the other
GPU users**, then build before taking it:

```sh
rtk cargo test --release --offline --lib --no-run

gpu() {
  rtk proxy python3 -I -B tools/gpulock.py run \
    --owner attention-validation --prio 5 -- "$@"
}

gpu cargo test --release --offline --lib causal_attention_generic_ \
  -- --nocapture --test-threads=1

gpu cargo test --release --offline --lib \
  metal_backend::tests::causal_attention_generic_nax_long_oracle \
  -- --ignored --exact --nocapture --test-threads=1

gpu cargo test --release --offline --lib \
  prefill_resident_d128_chunked_matches_single_chunk -- --nocapture --test-threads=1

gpu env SARAGOSSA_RUST_PREFILL_ATTN_NAX=0 \
  cargo test --release --offline --lib \
  metal_backend::tests::causal_attention_generic_kill_switch \
  -- --ignored --exact --nocapture --test-threads=1

gpu env SARAGOSSA_RUST_PREFILL_ATTN_STEEL_D256=0 \
  cargo test --release --offline --lib \
  metal_backend::tests::causal_attention_generic_kill_switch \
  -- --ignored --exact --nocapture --test-threads=1
```

The long oracle and the kill-switch tests fail if Metal is absent; the long
one also fails if NAX did not compile. The short tests keep the convention of
portable Metal tests and can be skipped without a device.

Qualification of 14 November 2026: the 45 short and long synthetic cases pass
on GPU, with a maximum NAX/naive gap of 3.30e-4. The CPU oracles, the d256
variants and the two kill-switches pass. The outputs of the d128 and d256
chunked resident prefills are bit-identical to the full block. The A/B probe
below is prepared, but no measurement campaign has been run.

## Explicit A/B measurement

The probe reuses the f32 inputs and the median of `commit_and_wait` from
`kb_attn_d128`. It removes the d128 pipeline for A (production naive
selector), restores it for B (Q/K/V conversions included), then checks the gap
over the whole output with the same 1e-3 threshold. It covers 32/8, 32/4 and
64/8 at 2048, 4096 and 8192 tokens. The outputs are checked to be finite. The
test imposes no speed figure.

```sh
gpu env KB_REPS=7 cargo test --release --offline --lib \
  metal_backend::tests::causal_attention_generic_nax_ab \
  -- --ignored --exact --nocapture --test-threads=1
```

Do not set the kill-switches for this measurement. `KB_REPS=1` reduces the
probe to one pass per path; the 8k naive reference is still slow.

## Greedy identity on local models

There was no local d128 model without sinks at qualification time: d128
greedy identity remains **unverified**. The synthetic oracles do not replace
it. The local d256 shapes 24/4 and 16/2 already used NAX before this change.
Qualification before/after base `59bd5d8`: Qwen3.8-27B-u4ls (24/4/256) and
Qwen3.6-35B-A3B-4bit (16/2/256), effective prompts of 2060 and 8204 tokens,
16/16 greedy tokens identical for the four cases; logits bit-identical.
This short check is not a guarantee for all prompts.

Compare the base binary to the candidate binary, with the same flags, the
same weights and the same prompts. `--kl-record` records real greedy tokens,
with no sampling and no near-tie exception.

Set `BASELINE`, `CANDIDATE` and `MODEL` to the local paths, then repeat for
each model concerned. The captures stay out of the public repository:

```sh
rtk cargo build --release --offline
OUT=$(mktemp -d)
export OUT
for n in 2048 8192; do
  gpu env SARAGOSSA_RUST_MTP_DECODE=0 "$BASELINE" \
    --model-dir "$MODEL" --prompt-tokens "$n" --max-tokens 16 \
    --kl-record "$OUT/before-$n"
  gpu env SARAGOSSA_RUST_MTP_DECODE=0 "$CANDIDATE" \
    --model-dir "$MODEL" --prompt-tokens "$n" --max-tokens 16 \
    --kl-record "$OUT/after-$n"
done
rtk proxy python3 - <<'PY'
import json, os, pathlib
root = pathlib.Path(os.environ['OUT'])
for n in (2048, 8192):
    a, b = [json.loads((root / f'{label}-{n}' / 'ref.json').read_text())
            for label in ('before', 'after')]
    assert a['prompt_ids'] == b['prompt_ids'], 'different prompts'
    assert len(a['forced_ids']) == len(b['forced_ids']) == 16
    assert a['forced_ids'] == b['forced_ids'], 'different greedy tokens'
    print(n, 'greedy identical: 16/16')
PY
```

The template may add a few tokens to the requested lengths; comparing the
`prompt_ids` guarantees that both runs received the same sequence.
