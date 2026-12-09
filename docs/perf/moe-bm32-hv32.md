# MoE BM32 prefill and gated delta hv32

The u4 gs64 BM32 grouped GEMM stays enabled by default and is available to
softmax routers, including the routed experts of the shared path. Softmax keeps
BM16 when `rows × top_k < 16 × experts`: BM32 padding doubles on small
uniform batches and the probes measure a regression. The sigmoid router keeps
its existing selection. The test overrides force both variants so they can
still be compared below the threshold. Grouping, padding and both GEMMs use
the same tile height. Unaligned shapes, u8 weights and missing pipelines keep
the 16 × 32 path. The historical kill-switch
`SARAGOSSA_RUST_FLINT_MOE_COOP_TILED=0` also covers softmax.

The NAX gated delta selects the hk16/hv32 and hk16/hv48 instantiations,
dk=dv=128, and sizes the grid on Hv. Other shapes and absent pipelines follow
the existing fallback. The bf16 state stays off the NAX path.
hv32 is opt-in through `SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1` (default OFF).
hv48 stays enabled by default as on main. Without the opt-in, hv32 follows the
existing sequential fallback. hv32 uses three compensated products
(hi×hi + hi×lo + lo×hi) in the existing MPP layout: the relaxed precision of
the hv48 port exceeds the 5e-4 bound on the T=512 probe. hv48 keeps its
historical mode. The kernel keeps the `log(max(g, 1e-6))` clamp of the hv48
variant.
`SARAGOSSA_RUST_PREFILL_LINEAR_NAX=0` disables both instantiations.

## Oracles

Build outside the lock, then run the GPU tests serially under the shared
lock. The ignored model tests require an explicit local path; they download
no weights.

```sh
rtk cargo test --release --all-features --lib --no-run
rtk proxy python3 tools/gpulock.py run --owner prefill-oracles --prio 10 -- \
  env SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1 \
  cargo test --release --all-features --lib -- --test-threads=1 --nocapture \
  softmax_coop_tiled_padding_boundary \
  gated_delta_nax_matches_naive_oracle \
  gated_delta_nax_unsupported_shape_or_pipeline_falls_back \
  moe_routed_coop_tiled_matches_16x32 \
  moe_shared_coop_tiled_matches_16x32 \
  moe_routed_rows_coop_full_matches_cpu \
  moe_routed_rows_coop_matches_gather_30b_multitile
```

NAX is compared against the CPU and the sequential scan for y and the final
state, with a non-zero initial state, at T=1,15,16,17,55,300, and also T=512
for hv32. The existing absolute tolerance of 5e-4 is unchanged. The MoE
oracles require bit identity, with unbalanced routings, empty experts, tails
and residue.

With the explicit opt-in, the model is compared under the four combinations
BM16/BM32 × fallback/NAX.
The prefix cache is off; the counters must prove which paths were used. This
test requires strictly identical greedy tokens on its short corpus; the
BM32/BM16 hidden states too, with an identical recurrence.

```sh
# MODEL is the local Qwen3.6-35B-A3B-4bit folder.
rtk proxy python3 tools/gpulock.py run --owner prefill-greedy --prio 10 -- \
  env SARAGOSSA_RUST_PREFIX_CACHE=0 SARAGOSSA_RUST_MTP_DECODE=0 \
  SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1 \
  SARAGOSSA_TEST_PREFILL_MODEL="$MODEL" \
  SARAGOSSA_TEST_PREFILL_PROMPT=tests/fixtures/rowsexact/code4k-1.txt \
  SARAGOSSA_TEST_PREFILL_LENGTHS=512,4096 SARAGOSSA_TEST_PREFILL_STEPS=32 \
  cargo test --release --all-features --lib -- --ignored --exact \
  qwen_loader::prefill_variants_tests::qwen_moe_prefill_variants_greedy_identity \
  --test-threads=1 --nocapture
```

`SARAGOSSA_TEST_PREFILL_PROMPT` accepts an external text file. Its tokens are
repeated or truncated to the requested lengths. Without a file, the test uses
a synthetic sentence about Rust. To extend the validation, change the corpus,
the lengths and the number of tokens; a pass only holds for the cases that
were run.

## Probes and A/B

The probes taken from kbench are ignored by default. `KB_REPS` is bounded
between 1 and 31 (default 5). `kb_moe_coop` compares softmax with 256 experts
top-8 and 512 experts top-10 over 64,128,512,4096 tokens, and reports the rows
actually padded, computed from the GPU indices. It requires bit identity.
`kb_gated_delta` compares seq f32, seq bf16 and NAX at Hv=32,48 and
T=512,4096,8192; y and the hv32 NAX/seq f32 state must stay within 5e-4.
The long hv48 check reports the gap without adding a bound to the historical
kernel; its short CPU oracle keeps its 5e-4 tolerance.

```sh
rtk proxy python3 tools/gpulock.py run --owner prefill-sondes --prio 10 -- \
  env SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1 KB_REPS=5 \
  cargo test --release --all-features --lib -- \
  --ignored --test-threads=1 --nocapture \
  metal_backend::tests::kb_moe_coop metal_backend::tests::kb_gated_delta
```

The integrated A/B below isolates C1, B1 and their combination. It uses the
same binary, greedy AR and id identity. The four ABBA blocks per comparison
are to be run separately from the short validations.

```sh
rtk cargo build --release --all-features
for lot in c1 b1 ensemble; do
  case "$lot" in
    c1) bm=1; nax=0 ;;
    b1) bm=0; nax=1 ;;
    ensemble) bm=1; nax=1 ;;
  esac
  rtk proxy python3 tools/gpulock.py run --owner "prefill-$lot" --prio 10 -- \
    python3 bench/ab.py run ".tmp/ab-prefill-$lot" \
    --a target/release/saragossa --b target/release/saragossa \
    --model-dir "$MODEL" --prompt-tokens 4096 --max-tokens 128 \
    --temperature 0 --blocks 4 --order abba --primary prefill_ms --identity ids \
    --env-a SARAGOSSA_RUST_PREFIX_CACHE=0 --env-b SARAGOSSA_RUST_PREFIX_CACHE=0 \
    --env-a SARAGOSSA_RUST_MTP_DECODE=0 --env-b SARAGOSSA_RUST_MTP_DECODE=0 \
    --env-a SARAGOSSA_RUST_FLINT_MOE_COOP_TILED=0 \
    --env-a SARAGOSSA_RUST_PREFILL_LINEAR_NAX=0 \
    --env-b "SARAGOSSA_RUST_FLINT_MOE_COOP_TILED=$bm" \
    --env-b "SARAGOSSA_RUST_PREFILL_LINEAR_NAX=$nax" \
    --env-b "SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=$nax"
  rtk proxy python3 bench/ab.py report ".tmp/ab-prefill-$lot"
done
```

## Short validation of 14 November 2026

M5 Max, three repetitions, uniform synthetic routing, shared lock. These wall
times are a padding probe, not a throughput campaign: the times are clearly
higher than the initial kbench measurements. The threshold stays
conservative; the ABBA campaign above must confirm the integrated gain on a
representative corpus.

| Experts/top-k | Tokens | Useful slots | BM16/BM32 rows | BM16/BM32 median (ms) |
|---|---:|---:|---:|---:|
| 512/10 | 64 | 640 | 6912 / 13824 | 23.94 / 31.97 |
| 512/10 | 128 | 1280 | 8192 / 16384 | 26.96 / 44.85 |
| 512/10 | 512 | 5120 | 8192 / 16384 | 48.71 / 57.95 |

The outputs of the eight MoE cases (256/8 and 512/10, four lengths) are
bit-identical. At exactly 16 slots/expert, the measurements depend on the
routing: the uniform case of this probe regresses, while kbench measured a
gain on 256/8 at 512 tokens. BM32 stays selected at this boundary to preserve
that already measured case.

The compensated hv32 version passes the CPU oracle (y and state, max gap
2.11e-6) and the sequential scan up to 8192 tokens (max gap 1.04e-5), without
relaxing 5e-4. The long historical hv48 probe reports about 1.12e-3; its
short oracle stays at 3.75e-4 and its computation has not changed.

On Qwen3.6-35B-A3B-4bit, `code4k-1` repeated/truncated to 512 and 4096
tokens: the 32 greedy tokens are identical in all four combinations. The
check verifies the hidden-state and generation paths separately: 40 BM32 calls
and 30 NAX hv32 calls per prefill when these variants are forced. The
BM16/BM32 hidden states are bit-identical. The eight final tests pass in
18.15 s under the lock.

The compensated NAX measurements have a single repetition: 4.66 ms at T=512,
6.05 ms at T=4096 and 9.44 ms at T=8192 against 3.62 / 11.32 / 22.59 ms for
seq f32. They are not a performance verdict, notably at T=512. The integrated
A/B and the additional repetitions are still to be run.

## Forced KL and choice of defaults

The measurement against main on Qwen3.6-35B-A3B-4bit uses a prompt of 4,709
tokens and 64 continuation tokens. The distributions are compared on the same
forced continuation, to isolate the numerical gap before a greedy divergence
amplifies it.

| Candidate configuration | Mean KL | Top-1 agreement |
|---|---:|---:|
| BM32 and NAX hv32 enabled | 2.3e-3 | 98.4 % |
| BM32 off, NAX hv32 enabled | 2.3e-3 | 98.4 % |
| BM32 enabled, linear NAX off | 0 | 100 % |

The ablation attributes the divergence to NAX hv32. BM32 keeps bit identity
on this case and stays enabled by default. The synthetic hv32 oracles and the
short corpus above pass, but do not guarantee greedy identity on this longer
prompt. hv32 therefore becomes opt-in; the analysis of an identity fix is in
progress. No oracle tolerance is relaxed. hv48 keeps its historical behavior
from main.

The oracle, probe and A/B commands above enable hv32 explicitly.
`SARAGOSSA_RUST_PREFILL_LINEAR_NAX=0` still takes priority over this opt-in
and also disables hv48.

### Checking the defaults after the switch to opt-in

On 14 November 2026, under the shared GPU lock, the candidate without compute
overrides matches the main reference (`def0a02`, the binary of the KL
measurement): mean and max KL are zero, top-1 agreement is 100 % over the 64
forced steps. A separate free greedy generation produces the same 64 token
ids as main (`--temperature 0 --max-tokens 64 --ignore-stop-tokens`). The
4,709-token prompt is the one from the ablation: 300 numbered notes about
printing, preceded by "Summarize the following notes.".

The oracles are replayed with the defaults (hv48 active, hv32 absent), with
`SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1` (both shapes active), then with the
global kill-switch (both absent). The seven targeted BM32/NAX tests, the hv32
probe up to 8,192 tokens and the four model combinations at 512/4,096 tokens
pass. The counters confirm 30 NAX hv32 calls per prefill with the opt-in. The
15 flag tests also pass, including the isolated cases default OFF, explicit
OFF, opt-in and priority of the global kill-switch.
