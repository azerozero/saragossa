# Speculative routing by prompt class

Active by default as soon as a DFlash drafter is loaded
(`SARAGOSSA_RUST_DFLASH_DRAFT_DIR`), disabled by `SARAGOSSA_RUST_SPEC_ROUTE=0`.
On `serve`, `run` and the CLI, unconstrained greedy decoding goes through the
MTP head only if the request is clearly prose (`spec_route::prefers_dflash`);
everything else, and all sampled decoding, stays on DFlash.

Cautious rule, kept after review: when in doubt, DFlash. MTP requires
all of the following:

- no tool declared in the request;
- no ```` ``` ```` fence anywhere in the conversation, assistant messages
  included;
- a non-empty last user message, in Latin script, with no code syntax
  (braces, `==`, `=>`, `def`, `fn`, `ident(`, indentation,
  `SELECT … FROM`…), no language or format name (ASCII, non-alphanumeric
  bounds, so also in the middle of CJK text) and no code word stem
  (`cod`, `fonction`, `program`, `compil`…), read in full. A nearby negation
  ("sans code") and "uniquement de la prose" cancel only the stems.

The price of this caution is paid on prose: a "vue" or a "go" is enough to
keep DFlash, and all non-Latin prose stays on DFlash.

Alternation within a conversation: when MTP (or AR) extends a prefix cache
entry that carries DFlash captures, it also extends those captures, and the
DFlash prefill seeds the committed MTP history on the GPU during the resident
prefill, as MTP does. Cost measured in the engine (`dflash_prefill ms=` line,
ABBA, load under 2): C1 150.5 against 147.5 ms (+2.0 %), C3 153.5 against
149 ms (+3.0 %), 32k 45.6 against 44.5 s (+2.5 %), against +5.7 % at 32k with
the old CPU seeding. A lazy seeding is impossible (the entry does not keep the
states of all positions) and resuming from a fresh history costs 26 % of MTP
decode (P1 41.5 against 30.4 tok/s). The two-worker TTFT comparison is
unusable: its A/A already shows +27 % on C1. The MTP turn therefore reuses the
entry of the DFlash turn, and the next DFlash turn reuses the MTP entry,
without a full prefill (oracle
`spec_route_alternation_reuses_prefix_real_model`, below and above 16k).

Embedding classifier (opt-in, `SARAGOSSA_RUST_SPEC_ROUTE_EMBED_DIR=<local
snapshot of multilingual-e5-small>`, never downloaded): it replaces the "Latin
script" rule once code indicators are ruled out, so that non-Latin prose is
also sent to MTP. 160 reference examples (10 per class and per
language: fr, en, es, de, zh, ja, ko, ru, `src/spec_route/refs.json`), mean of
the 5 best cosines code minus prose, MTP only below −0.01. Held-out set of 64
instructions (`tools/fixtures/spec_route_embed_test.json`): 61 correct,
3 prose prompts kept on DFlash, no code sent to MTP. Median latency
35 ms, p95 44 ms on CPU (1-min load 4.7): far from the 2 ms target, hence
the opt-in. Test: `embed_router_accuracy_and_latency` (ignored without weights).

## Why DFlash loses on prose

The data from the November 15 campaign (`mtp-dflash-fusion-results.json`
on `perf/mtp-dflash-fusion`) is enough. A DFlash turn, that is tree B = 8 and
the row-wise verification of the trunk, costs 87 to 126 ms whatever the
acceptance. The break-even against MTP is therefore this cost divided by the
time per MTP token:

| Case | Tokens per DFlash turn | ms per turn | ms per MTP token | Break-even | Winner |
|---|---|---|---|---|---|
| C1 | 7.76 | 116 | 18.2 | 6.4 | DFlash |
| C2 | 5.12 | 96 | 22.1 | 4.3 | DFlash |
| C3 | 7.11 | 106 | 18.5 | 5.7 | DFlash |
| C32 | 7.76 | 126 | 22.1 | 5.7 | DFlash |
| P1 | 3.05 | 93 | 23.9 | 3.9 | MTP |
| P2 | 3.05 | 87 | 23.5 | 3.7 | MTP |
| P3 | 3.94 | 95 | 23.2 | 4.1 | MTP |
| P32 | 2.72 | 91 | 28.7 | 3.2 | MTP |

Turns are estimated by `proposed − accepted`, since the path walked
counts one failure per turn. The computation can be replayed with
`python3 -I -B tools/spec_route_diag.py mtp-dflash-fusion-results.json`.
The `accepted / proposed` rate separates the two classes poorly: 61-73 % on
prose against 79-86 % on code. What separates them is the length of the
accepted prefix. The drafter, a block diffusion model, extends code well
but rarely more than 2 or 3 tokens of free-form text. Prose then falls below
the break-even of about 4 tokens per turn, and MTP, at 23-29 ms per
token, wins.

## Signals examined

- **Acceptance of the first N DFlash turns.** This signal was already measured
  on October 19 and October 20 in the integrated version, without re-prefill. It
  triggers on the first eligible turn on prose (tokens 21-35) and never on
  code (10 runs out of 10). It separates well, but it always pays for the slow
  DFlash start, and it errs on "code + explanation" instructions (T0,
  T2), whose prose introduction tips it to MTP although DFlash wins on the
  body of the answer (+22 % on T0 at 500 tokens). The integrated switch never
  caught up with MTP on any prose (verdict A). This signal therefore stays
  discarded and we did not redo it.
- **Early MTP acceptance.** 61-67 % on prose against 76-88 % on code: the
  classes almost overlap with C2 (76 %). Also, going from MTP to DFlash
  would require the target-layer captures over all the generated text. Signal
  discarded.
- **Instruction class (kept).** It is known before prefill and costs
  nothing. Only the last paragraph counts, limited to its last 400
  characters: a technical file to summarize (T7) contains code without asking
  for any. The test is a fixed list of code words (languages, `code`,
  `fonction`, `implement*`, `program*`, `script`, a ```` ``` ```` fence),
  cancelled by a negation within the two preceding words ("sans code")
  or by "uniquement de la prose". On the corpus, the separation is
  11 out of 11 in output class: C1-C3, C32, T1, T6 and T0 are classed as code,
  P1-P3, P32 and T7 are classed as prose (test `spec_route::tests::corpus_classes`).
  The mixed cases all go to DFlash: M1 (= T0, code + explanation),
  M2 (explanation with a short Python example) and M3 (code provided, explanation
  requested). They are measured below.

## ABBA measurement of November 16, 2026

The protocol follows the one from November 15: 27B u4ls, MTP sidecar, DFlash 2
drafter in u4, 256 greedy tokens without EOS, cold prefix, MTP without lookup,
one warm-up per mode excluded, then the order AR, MTP, DFlash, routing followed
by the reverse order. There are six passes per short case and four per 32k case.
Everything goes through the public production APIs: `generate_greedy_mtp_routed`
with `allow_dflash` false (MTP), true (DFlash) or set by the classifier
(routing). The Mac was idle (night). The 1-min load is recorded before each
series and each pass, and the results keep it.

Decode throughput in tok/s, medians. "Routing / best" is the paired gain
of routing over the best of the two modes, median and 95 % bootstrap CI.

| Case | Class | AR | MTP | DFlash | Routing | Choice | Routing / best |
|---|---|---|---|---|---|---|---|
| C1 | code | 30.9 | 54.7 | 68.1 | 68.0 | DFlash | −0.98 % [−2.12; 0.65] |
| C2 | code | 31.4 | 47.3 | 56.7 | 56.6 | DFlash | +0.14 % [−0.21; 0.47] |
| C3 | code | 31.4 | 54.6 | 69.1 | 69.4 | DFlash | +0.35 % [0.16; 0.42] |
| P1 | prose | 31.2 | 41.6 | 32.2 | 41.5 | MTP | −0.32 % [−0.70; 0.54] |
| P2 | prose | 31.4 | 41.9 | 35.5 | 41.7 | MTP | −0.32 % [−0.77; −0.13] |
| P3 | prose | 31.4 | 43.2 | 41.0 | 43.1 | MTP | −0.42 % [−0.90; −0.12] |
| M1 | mixed | 29.9 | 47.3 | 65.1 | 66.8 | DFlash | +1.60 % [0.44; 3.14] |
| M2 | mixed | 30.5 | 44.2 | 45.4 | 46.4 | DFlash | +1.75 % [0.27; 2.35] |
| M3 | mixed | 30.7 | 43.7 | 45.1 | 45.6 | DFlash | +0.96 % [0.38; 3.27] |
| C32 | code | 27.0 | 45.5 | 62.2 | 62.4 | DFlash | −0.35 % [−1.19; 0.41] |
| P32 | prose | 26.9 | 35.0 | 30.1 | 35.2 | MTP | +0.81 % [−1.74; 1.58] |

Load during the short series: 1-min load at most 2.1 (code) and 2.3 (prose),
with no compiler. The mixed series crossed a peak of 20.7, with at most one
compiler seen. The ratios stay paired. A first 32k series crossed up to 15
compilers (C32 routing −12.9 %, CI [−29.8; 0.5]). It is discarded and replayed
with `--calm-wait 90`, which waits before each pass for a load under 2 with no
compiler: 1-min load from 1.1 to 2.0 on the measured passes, no compiler.

Reading:

- Per class, routing matches the best of the two modes within ±1 %, inside the
  ±2 % criterion. It does not regress on any code case.
- On the mixed 256-token cases, DFlash stays ahead of MTP (+3 % to +38 %),
  even when the answer is mostly prose (M2, M3). Sending these instructions
  to DFlash is therefore correct at this budget.
- Gain of routing over the current default when the drafter is loaded (DFlash
  everywhere): +29 % (P1), +18 % (P2) and +5 % (P3) on short prose, +17 %
  on 32k prose. Code does not change.

## Greedy identity

No divergence: every measured generation, warm-ups included, produces
exactly the 256 AR IDs of the same case. The real-model oracles
`dflash_resident_matches_cpu_loop_real_model` (completed by the routing to
MTP) and `dflash_tree_resident_matches_chain_and_ar_real_model` pass.

## Reproduction

```sh
taskpolicy -b cargo build --release --bins --example spec_route_measure
python3 -I -B "$GPU_LOCK_TOOL" run --owner spec-route --prio 5 -- \
  taskpolicy -b python3 -I -B tools/bench_spec_route_pairwise.py \
    --binary target/release/examples/spec_route_measure \
    --model "$MODEL" --drafter "$DRAFTER" --output .tmp/spec-route \
    --repeats 6 --calm-wait 90 --ids C1 C2 C3
```

The corpus is in `tools/fixtures/spec_route_prompts.json`. Without `--ids`,
the script measures all eleven cases. It refuses to run outside the GPU lock,
removes inherited `SARAGOSSA_*` flags and writes the manifest, `results.jsonl`
(IDs, routing choice, load) and `summary.json`. The protocol's CPU tests are
run with `python3 -I -B tools/test_bench_spec_route_pairwise.py`.

The summaries, the recorded load and the fingerprints of each series are in
[spec-route-results.json](spec-route-results.json), without the IDs or local paths.

## Default decision

The criterion (within ±2 % of the best on each class, no regression on code)
is met on all eleven cases, short and 32k. The maintainer approved enabling it
by default after review; kill-switch
`SARAGOSSA_RUST_SPEC_ROUTE=0`.

Limits of the heuristic: its word list is fixed and the measured budget is 256
tokens. On long prose (500 tokens and more), DFlash sometimes caught up with
MTP (T0, T2 in phase 7). These two prompts are nonetheless code requests,
which routing already sends to DFlash.
