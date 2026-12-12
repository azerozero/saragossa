# Five-to-eight-row verify: arm B is not adopted

Campaign "cinq-lignes", 9-10 December 2026, 52/52 steps done. Verdict:
`default_allowed = false`. The defaults on `main` do not change, and arm B stays
opt-in. This note records the frozen protocol, the result and the failures.

## Question and arms

Verification of M = 5..8 rows (MTP depth 4 gives M = 5).

- A (main default): `qmm_skinny` GEMM from 5 rows.
- B: `SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH=9` and `SARAGOSSA_RUST_QMVT_O4=1`, so
  M = 5..8 goes to the exact qmv-T kernel with four outputs per simdgroup.

The earlier v3 series (+14.5 % decode, one prompt, context 4096, MTP depth 4) was
judged insufficient to flip a default.

## Frozen protocol

Written and hashed before any measurement (`gel.sha256` over `protocole.md`,
`protocole.json`, `campagne.py`).

- Binary: `examples/spec_route_measure.rs`, release build, JSONL worker, cold
  prefix (`SARAGOSSA_RUST_PREFIX_CACHE=0`), greedy, 256 tokens without EOS.
- Models: M1 `Qwen3.8-27B-4bit` (dense u4 gs64, DFlash2 drafter); M2
  `Qwen3.6-35B-A3B-MTPLX-Optimized-Speed` (MoE u4 gs64, MTP head, no drafter).
- Prompts: `code`, `prose`, `multilingue`. Contexts: 512, 4096, 16384, 32768.
- Modes: `mtp` (production, depth 2, lookup 8 on long prompts), `mtp4` (depth 4,
  five-row verify), `dflash` (M1 only), `ar` (phase 0 reference only).
- Phase 0 counts `[dispatch_path]` lines with 5 <= M <= 8 per arm. A cell is
  *concerned* when B routes at least one qmv-T and A at least one skinny call in
  that range. Other cells are non-regression witnesses.
- Measurement: 6 blocks per model, ABBA / BAAB order, one fresh worker per pass,
  `gpulock --prio 10`, load average < 2 before each pass.
- Analysis: per block r_b = mean log B - mean log A; gain = exp(mean r_b) - 1;
  95% CI from a Student interval with 5 degrees of freedom (t = 2.5706); exact sign-permutation
  p-value (64 permutations). Same for end-to-end speed (1/total_ms).
- Default activation requires all of: (1) identical ids across the 24 runs of each
  cell; (2) in every concerned cell, decode gain >= +2.0 % with 95% CI lower bound
  > 0; (3) in every cell, 95% CI lower bound >= -3.0 % for decode and end-to-end;
  (4) coverage (M1 mtp4 at 512 and 4096 concerned, at least one M2 cell concerned,
  all 6 blocks valid).
- Known limits: one host (M5 Max), no thermal isolation beyond the load gate,
  worker rather than `serve`, deterministic (non-randomized) ABBA order,
  repetitive context filler that may favour n-gram lookup, and B changes two
  settings at once (no O2-only arm).

## Verdict

```
identity: false   gain: false   no_regression: false   coverage: true
default_allowed: false
```

B loses 30-35 % decode on M1 `mtp4` (-30.1 to -35.3 %, every point estimate below -30 %) and
2-6 % on M2 `mtp4` (-2.3 to -6.1 %). Gain, non-inferiority and identity all fail;
only coverage passes. Witness cells show mixed small effects (for example M1/mtp/prose/512 at -2.2 %
[-3.2, -1.2]); the decode and end-to-end witnesses are listed in the campaign
table.

## Concerned cells

Decode and end-to-end columns are B relative to A. 25 of 60 cells are concerned
(all `mtp4` cells of both models, plus `M2/mtp/multilingue/16384`).

| cell (model/mode/prompt/ctx) | identity A=B | A tok/s | B tok/s | decode % [95% CI] | end-to-end % [95% CI] |
|---|---|---|---|---|---|
| M1/mtp4/code/512 | yes | 58.8 | 38.0 | -35.3 [-35.5, -35.1] | -32.3 [-32.7, -32.0] |
| M1/mtp4/prose/512 | yes | 36.9 | 24.3 | -34.2 [-34.4, -33.9] | -32.2 [-32.4, -31.9] |
| M1/mtp4/multilingue/512 | yes | 29.2 | 19.5 | -33.9 [-34.5, -33.3] | -32.3 [-32.8, -31.9] |
| M1/mtp4/code/4096 | yes | 52.6 | 36.0 | -31.6 [-32.9, -30.1] | -19.4 [-21.5, -17.3] |
| M1/mtp4/prose/4096 | yes | 32.7 | 22.0 | -32.5 [-33.4, -31.5] | -22.8 [-24.1, -21.5] |
| M1/mtp4/multilingue/4096 | yes | 27.7 | 18.7 | -32.2 [-32.6, -31.8] | -23.9 [-24.5, -23.4] |
| M1/mtp4/code/16384 | yes | 51.3 | 35.4 | -31.4 [-32.3, -30.6] | -9.0 [-9.5, -8.6] |
| M1/mtp4/prose/16384 | yes | 32.0 | 22.1 | -31.0 [-31.2, -30.8] | -11.8 [-12.0, -11.7] |
| M1/mtp4/multilingue/16384 | yes | 28.2 | 19.5 | -31.2 [-31.7, -30.8] | -13.2 [-14.0, -12.4] |
| M1/mtp4/code/32768 | yes | 47.2 | 33.1 | -30.1 [-30.3, -29.8] | -4.9 [-5.4, -4.4] |
| M1/mtp4/prose/32768 | yes | 29.8 | 20.9 | -30.1 [-30.3, -29.9] | -6.7 [-7.2, -6.2] |
| M1/mtp4/multilingue/32768 | yes | 27.0 | 18.8 | -30.3 [-30.6, -30.1] | -7.3 [-7.8, -6.7] |
| M2/mtp4/code/512 | yes | 163.4 | 153.7 | -6.1 [-6.2, -5.9] | -5.5 [-5.6, -5.4] |
| M2/mtp4/prose/512 | yes | 138.7 | 133.2 | -4.1 [-4.4, -3.8] | -3.8 [-4.0, -3.5] |
| M2/mtp4/multilingue/512 | yes | 128.5 | 123.4 | -4.1 [-4.4, -3.8] | -3.8 [-4.1, -3.6] |
| M2/mtp4/code/4096 | yes | 151.5 | 143.3 | -5.5 [-6.2, -4.9] | -3.9 [-5.1, -2.6] |
| M2/mtp4/prose/4096 | yes | 133.0 | 127.5 | -4.1 [-4.4, -3.8] | -3.1 [-4.2, -2.0] |
| M2/mtp4/multilingue/4096 | yes | 117.3 | 113.2 | -3.5 [-3.7, -3.4] | -2.6 [-2.8, -2.4] |
| M2/mtp4/code/16384 | yes | 142.6 | 135.2 | -5.1 [-5.3, -4.9] | -1.5 [-2.1, -0.9] |
| M2/mtp4/prose/16384 | **NO** | 115.8 | 112.2 | -3.1 [-3.4, -2.8] | -1.2 [-4.4, +2.0] |
| M2/mtp/multilingue/16384 | yes | 116.5 | 115.8 | -0.5 [-1.0, -0.1] | -0.3 [-3.4, +2.9] |
| M2/mtp4/multilingue/16384 | **NO** | 108.9 | 106.3 | -2.3 [-2.7, -1.9] | -0.9 [-3.3, +1.6] |
| M2/mtp4/code/32768 | yes | 134.3 | 127.3 | -5.4 [-5.9, -4.8] | -1.3 [-2.1, -0.4] |
| M2/mtp4/prose/32768 | yes | 110.0 | 106.6 | -3.2 [-3.7, -2.8] | -0.9 [-2.0, +0.2] |
| M2/mtp4/multilingue/32768 | **NO** | 103.4 | 98.7 | -4.5 [-4.8, -4.3] | -0.9 [-2.0, +0.2] |

The full 60-cell table (52 is the number of execution steps), including the witnesses, is in the campaign's
`analysis.md` / `analysis.json` (not committed here).

## Declared deviation D1 (10 December 2026): worker rebuilt to load M2

- Cause: the protocol was frozen without trying to load M2. The frozen worker
  (sha256 `90e07a19...`) failed at load with `MissingWeight`: `mtp.safetensors`
  stores the experts unstacked (`mtp.layers.0.mlp.experts.{N}.{gate,up,down}_proj`,
  affine u4 gs32) and the loader expected the fused layout. No M2 measurement
  existed.
- Change: worker rebuilt at `bc3923f1` (= `f3f28bcb` plus the loader fix of
  PR #440), sha256 `09013dbb...`. The fix only touches MoE MTP heads with
  unstacked experts: it requantizes them to affine u4 gs64 and keeps the norms of
  this export as stored. Previous values are kept under `deviations` in
  `protocole.json`; the old binary and failed stderr are archived.
- Unchanged: every threshold, criterion, model, prompt, context, mode, arm, block
  count, order, gate and the analysis.
- Reused steps: `phase0-M1-A` and `phase0-M1-B` were kept, which breaks the
  "results are not reused" rule (declared). M1 has a dense MTP head that the fix
  does not reach, and the rebuilt worker reproduces the `phase0-M1-A` ids for
  `ar`, `mtp`, `mtp4`, `dflash` (code, 512). Not re-checked: arm B and the other M1
  cells, nor the dispatch counts used to classify concerned cells; that rests on
  the source diff `f3f28bcb..bc3923f1`, which only changes `src/decoder/mtp.rs`.
- M2 load check: a 512-context, 32-token trial on arms A and B gave ids identical
  to `ar` in `ar`, `mtp`, `mtp4`, with 15 drafts accepted per MTP mode.
- Astra reviewed the deviation text (OK with reservations, since addressed).

## The three identity failures

All three are M2 `mtp4`: prose 16k, multilingue 16k, multilingue 32k. In each, the
12 A runs agree with each other and the 12 B runs agree with each other, but A and
B differ, so the output is stable within each arm across the observed runs and depends on
the arm.
First diverging position (zero-based index into the 256 generated tokens) comes
from the phase-0 ids, arm A against arm B:

| cell | first A/B divergence | A vs `ar` | B vs `ar` | shape of the divergence |
|---|---|---|---|---|
| M2/mtp4/prose/16384 | index 198 | index 129 | index 129 | A and B differ after a shared prefix; both already left `ar` at 129 |
| M2/mtp4/multilingue/16384 | index 72 | index 69 | index 69 | A=97094, B=96307 at index 72; tokens agree at 73-76, then differ at 77 and from 163 to the end (95 differing positions) |
| M2/mtp4/multilingue/32768 | index 91 | index 91 | index 124 | B follows `ar` at 91 where A deviates; B leaves `ar` at 124; 165 differing positions |

Classification: **undecided**. A near-tie flip is still a real output change; the
open question is small numerical perturbation versus a larger numerical or
implementation error. The logit margin at the diverging position is not
recorded in the result files (records hold only `ids_sha256`, speed and
acceptance counters; phase 0 holds ids and dispatch counts, no logits), so a
near-tie cannot be separated from a real divergence from the data. Indications
only:

- Arm A itself departs from the `ar` reference near the same positions (129, 69,
  91), so speculative verify at these contexts is already not bit-identical to
  autoregressive decoding. That is compatible with reduction-order sensitivity
  (and so with near-ties) but does not prove it.
- At 32k, B matches `ar` at the first A/B divergence where A does not. That does
  not rule out a B-specific defect elsewhere (B leaves `ar` at 124).
- At 16k multilingue the streams agree again for four tokens (73-76) after the
  first difference, which fits a local flip, but they differ again later.
- Acceptance counts differ between arms (for example prose 16k, 89 vs 91
  accepted); this fits either explanation and does not separate them. The `rows_exact_qmvt` oracles check kernel
  equality, not end-to-end greedy ids.

Settling it needs top-2 logits at the first diverging position on an identical
prefix for both arms (a worker option that dumps the margin and candidate order), which was not part of the frozen
protocol. Since B already fails gain and non-inferiority by a wide margin, the
identity question does not change the decision.

## Conclusion

`main`'s default is unchanged (skinny from 5 rows, O4 off). Arm B is not adopted:
it is 30-35 % slower on M1 `mtp4` and 2-6 % slower on M2 `mtp4`. The two settings
stay available as opt-in for experiments. No threshold was changed after the
freeze.

## Addendum (12 December 2026): O2 qmv-T alone at 5-6 rows, u4 skinny floor moved to 7

The campaign above changed two settings at once. Follow-up series C1 (frozen protocol, 3
ABBA blocks per model, same worker, models, prompts and filler, contexts 512 and 4096)
isolated the O2 qmv-T, without O4:

- A: `main` default (skinny from 5 rows).
- B: `SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH=7`, so u4 M = 5..6 goes to the O2 qmv-T.
- P: B plus `SARAGOSSA_RUST_QMVT_PREP_REPEAT=2` (prices one qmv-T prep).

Analysis as above, with 2 degrees of freedom (t = 4.3027). With three blocks the
sign-flip p cannot go below 0.25, so the CI is the decision tool.

### Where verify batches land (phase 0, dispatch traces)

| mode | u4 qmv-T M | u4 skinny M |
|---|---|---|
| M1 `mtp4`, arm A | none | 5 (plus 9 on code/4096: lookup) |
| M1 `mtp4`, arm B | 5 | 9 on code/4096 only |
| M1 `dflash`, A and B | 3, 4 (tree budget 3) | 9 |
| M2 `mtp4`, arm A | 3, 4 (rare) | 5 (plus 9 on code/4096) |

Over the whole M1 phase 0, the only difference between A and B is 121,079 u4 calls at
M = 5 moving from skinny to qmv-T, all of them `mtp4`. No mode verifies at M = 6..8,
and the `dflash` dispatch histogram is identical in A and B.

### B vs A

| cell | tok/s A | tok/s B | decode % [95% CI] | end-to-end % [95% CI] | A=AR | B=AR |
|---|---|---|---|---|---|---|
| M1/mtp4/code/512 | 59.0 | 69.2 | +17.3 [+16.7, +17.8] | +14.9 [+14.5, +15.4] | yes | yes |
| M1/dflash/code/512 | 68.8 | 65.7 | -4.3 [-4.9, -3.7] | -3.7 [-4.2, -3.2] | yes | yes |
| M1/mtp4/prose/512 | 37.5 | 41.1 | +9.7 [+9.2, +10.1] | +8.5 [+8.3, +8.7] | yes | yes |
| M1/dflash/prose/512 | 48.2 | 47.5 | -1.9 [-3.6, -0.2] | -1.8 [-3.5, -0.1] | yes | yes |
| M1/mtp4/code/4096 | 53.6 | 59.6 | +10.4 [+8.0, +12.8] | +3.1 [-1.1, +7.6] | yes | yes |
| M1/dflash/code/4096 | 63.0 | 61.4 | -2.6 [-7.7, +2.8] | -2.5 [-8.0, +3.3] | yes | yes |
| M1/mtp4/prose/4096 | 32.2 | 36.5 | +10.7 [+1.1, +21.2] | +6.3 [+3.5, +9.2] | yes | yes |
| M1/dflash/prose/4096 | 40.5 | 40.8 | +0.4 [-3.5, +4.4] | -0.2 [-3.2, +2.9] | yes | yes |
| M2/mtp4/code/512 | 162.9 | 165.4 | +1.6 [+1.4, +1.7] | +1.4 [+1.3, +1.5] | yes | yes |
| M2/mtp4/prose/512 | 138.4 | 139.6 | +0.9 [+0.5, +1.3] | +0.8 [+0.5, +1.1] | yes | yes |
| M2/mtp4/code/4096 | 151.3 | 153.4 | +1.4 [+1.1, +1.6] | +1.5 [-0.6, +3.6] | yes | yes |
| M2/mtp4/prose/4096 | 132.5 | 133.9 | +1.2 [+0.7, +1.7] | +1.2 [+0.0, +2.4] | yes | yes |

P vs B: running every qmv-T prep twice costs at most about 1 % decode (-1.3 to +1.2 %,
most CIs include 0). That bounds what sharing one prep between gate/up or q/k/v could
save, so it is not pursued now. A side series
(MIN_BATCH = 9 with O4 off) gave the same `mtp4` gains: the 30-35 % loss of the first
campaign came from O4, not from the qmv-T at 5-8 rows.

### Rule adopted

Departure from the C1 protocol, declared: its reading section said "no default flips
from this series" and set a non-regression bound (CI lower bound >= -3 % in every
cell) that M1 `dflash` code/512 misses (-4.9 %). The flip was decided afterwards by the
maintainer on two grounds: the phase-0 traces show that `dflash` never reaches the
changed routing (see the dispatch table above), and MTP, the mode that does, gains in
every cell with ids equal to AR. No threshold of the frozen protocol was edited.

The u4 skinny floor defaults to 7: u4 batches of 3 to 6 rows use the exact qmv-T, 7 rows
and more use the skinny GEMM. u2/u3 keep the floor at 5 (they have no qmv-T, and 5-6
rows would otherwise fall back to the replicated qmv), and so does u4 when
`SARAGOSSA_RUST_QMVT_SMALL=0`. `SARAGOSSA_RUST_QMM_SKINNY_MIN_BATCH` still overrides
the floor for every width; `=5` restores the previous default.

Why 7 rather than 6: no measured mode verifies at M = 6, so 6 and 7 route identically
on these workloads, and 7 is the value that was measured.

Known cost: B measured -4.3 % decode on M1 `dflash` code/512 and -1.9 % on prose/512
(indistinct at 4096). The `dflash` dispatch histogram is identical in A and B, so this
routing change cannot explain the difference by itself; it may be an order or thermal
effect of the short series. It is recorded as an observed cost, not attributed. MTP is
the default speculative mode when a head is present, and DFlash is opt-in.

The folded x2 skinny (C2, `SARAGOSSA_RUST_QMM_SKINNY_FOLD=1`) failed its stop gate
(`skinny_fold_microbench`, gate/up 5120->17408 M = 8 cold: folded median 0.175 ms
against a 0.14 ms threshold, unfolded 0.194 ms) and was not
measured end to end. It is not shipped; its branch `perf/qmvt-o2-skinny-fold` stays
unmerged.
