# Guarded thermal mode: measured cost (Dec. 9-11, 2026)

Model: Qwen3.8-27B-4bit, on an M5 Max. This measures the opt-in
`--power guarded` mode (PR #439) against `--power quiet`.

## Conclusion

On a 4096 -> 256 token burst, guarded mode decoded about 70 % slower than
quiet mode and spent less time above the temperature target, with identical
outputs. It stays opt-in; no default changes.

The decode cost does not come from the guard's pauses. It comes from two
controller choices: the share restarts at 10 % after each pause, and the 30 W
system cap sits at the draw of a 10-20 % share, so the share never climbs
back. The pauses fall in the prefill and show up as about 5 s more TTFT. The -70 % figure also compares against
a quiet baseline that is still in its fast start-up transient. See "Where the
cost comes from" below.

## Protocol (pre-registered)

Frozen before any v4 reading (`validation.preregistered.md`):

- Arms: A = `--power quiet`, B = `--power guarded`. Same target (60 °C), same
  system cap (30 W), `--gpu-share 100`; `--power` is the only difference.
- Load: HTTP prompt of exactly 4096 tokens, 256 output tokens, greedy, MTP
  depth 4 on the exact path, fresh server per pass, warm-up 512 -> 32 tokens.
- Design: 3 valid ABBA blocks (12 valid passes). Unit of analysis = block.
- Admission gates, 3 consecutive readings 10 s apart: max SMC `Tg*` <= 45 °C,
  `loadavg[0] < 2`, no foreign process > 50 % CPU. Each gate waits up to 900 s.
- Exclusion: foreign load, timeout, server exit, truncated response, wrong
  fingerprint or divergent text excludes the pass and its whole block. All
  accepted passes must produce identical text. Stop after 3 valid blocks, 3
  consecutive excluded blocks, or 6 attempts. Any GPU reading >= 85 °C stops
  the pilot.
- Statistics: mean of log(tok/s) B minus A per block; Student 95 % CI on the 3
  differences (df = 2).
- Our own `MTLCompilerService` is tolerated only if its responsible pid is our
  server; any other process above 50 % CPU is foreign.

## Results (v4, second attempt)

3 valid blocks (attempts 2, 4, 6); attempts 1, 3 and 5 were excluded for
`foreign_cpu`. Medians over 6 passes per arm:

| Metric | A quiet | B guarded |
|---|---:|---:|
| Decode tok/s | 24.1 | 6.2 |
| TTFT (s) | 4.9 | 10.0 |
| Prefill tok/s | 811 | 386 |
| End-to-end tok/s | 16.3 | 4.9 |
| Max GPU temperature (°C) | 79.8 | 79.0 |
| Time above 60 °C (s, summed) | 80 | 28 |
| Guard paused (s, summed) | 0 | 50 |

Guarded vs quiet decode: **-70.3 %, 95 % CI [-84.1, -44.6]** (3 blocks).

The prefill tok/s row is `4096 / (prefill_ms / 1000)`, where the server's
`prefill_ms` is the request time minus the decode loop. For B it includes the
paused wait described below, so it is not a prefill kernel speed.

### Where the cost comes from

Read from the per-pass `server.log`, `request.json` and `request-sensors.json`
of the six B passes:

- **One pause per pass, inside prefill.** Each guarded pass paused exactly
  once. The pause started 1.1 to 2.2 s after the request was sent, when the
  prefill heated the GPU fast enough for the predicted max (reading plus 2 s
  of slope) to cross 59 °C, and ended at 9.5 to 10.6 s, which is
  the TTFT. The prefill already submitted keeps running (the gate only holds
  new submissions), and the first decode submission waits for the gate to
  reopen. The 50 s of summed pause therefore overlaps prefill work; what it
  costs is the TTFT increase, about +5 s per pass (median 10.0 s against
  4.9 s, 31 s summed). The logs do not separate the blocked wait from a
  slower prefill at the pre-pause share. `decode_ms` contains no paused time; the 0.0 to
  0.2 s the sampler attributes to decode is the 0.5 s sampling resolution.
- **The share restarts at 10 % after the pause.** On resume the controller
  sets the duty share to 10 % (`src/power_mode/guarded.rs`, `self.duty.share =
  MIN_SHARE`), whatever it was before (42-90 % in these passes). It then climbs
  by 1 point per second.
- **The 30 W system cap pulls it back down.** The regulator drops the share
  by 5 points when the predicted temperature reaches 57 °C (target - 3) or the
  5 s mean system power reaches the cap (`src/power_mode.rs`,
  `Regulator::push`), and raises it by 1 only below 54 °C and 27 W. In every
  B pass the decode share saw-tooths between 10 and 18-20 % for the whole 256
  tokens. During decode the GPU max stays at 46-55 °C and never rises more
  than 1.2 °C in a second, so the predicted reading stays under 57 °C in 4 of
  6 passes (at most 57.1 °C in the other two): the drops come from the power
  cap. The guarded log does not record watts, but the behaviour says the 5 s
  mean crosses 30 W once the share reaches 18-20 %. The quiet arm, at higher
  shares, logged 52-175 W.

So the decode rate of B (6.2 tok/s) is the rate at a 10-20 % duty share, not a
cost of the pauses.

### What the quiet baseline measures

Quiet mode starts each fresh server at a high share (71-81 % in the log just
before the request) and loses it within the request (about 15 s): the share falls
to 28-29 % by the end (18 % in one pass), driven by the same 30 W cap
(52-175 W logged) and a GPU above its target. The A decode rate (24.1 tok/s) is therefore a start-up transient.
One A pass (attempt 6, pass 3-A) started lower and reached 18 %: it decoded at
10.4 tok/s, against 6.2 and 6.4 tok/s for the B passes of the same block. The -70 %
figure holds for a 256-token burst from a cold, fresh server; it is not a
steady-state cost. The steady-state gap was not measured; that pass suggests
it is much smaller.

### Time above the target

Guarded spent less time above 60 °C (28 s against 80 s summed), but for
reasons that differ from "the guard kept the GPU cool":

- All of B's time above 60 °C is in the prefill spike (peak 71-79 °C, close to
  quiet's 76-80 °C, because the running prefill is not interrupted). During
  decode B never exceeded 60 °C, because the cap throttle held the share at
  10-20 %.
- The window stops at the end of the request. Five of the six quiet passes
  end at 65.5-66.7 °C, still above the target, and that tail is not counted
  (the sixth, the slow 29.7 s pass, ends at 56.6 °C).
- The two modes do not regulate on the same reading: quiet uses the mean of
  the `Tg*` sensors, guarded uses their maximum (`PowerConfig::temp_c` in
  `src/power_mode.rs`). The table reports the maximum for both.

### Protocol deviation

The pre-registered protocol says that "a restarted pilot keeps its first
deadline and its finished attempts". The second v4 run did not: it started a
fresh 6 h deadline on Dec. 11 at 03:35, and moved the first run's attempts,
including its one valid block, to `v4/attempt1/` instead of counting them. The
three blocks above all come from the second run. The dropped block (-71.8 %
decode, no CI) agrees with them, but the run is not the pre-registered one in
this respect.

Before this run: v1 and v2 each stopped at 0/3 valid blocks (our own shader
compiler counted as foreign; monitoring noise).

## C3b: rerun with the controller fix (Dec. 12, no valid block)

PR #453 keeps the regulator's share after a thermal pause and drops the
default system power cap in guarded mode. C3b re-measures with that binary
(commit `644620e2`), pre-registered as v5 (`v5/validation.preregistered.md`):
the v4 protocol with 1024 output tokens, `--power-watts 300` in both arms (a
cap that never triggers), the per-sample share logged, no trials.

Result: **no valid block, no figure.** v5 stopped at 0/3 blocks after three
consecutive exclusions for foreign CPU during measurement: `awk`, then the
macOS background daemons `corespotlightd` and `spotlightknowledged.updater`
(50-97 % CPU). v6, the same protocol rerun as a new pre-registration with the
same source and binary, stopped the same way (`corespotlightd`,
`mediaanalysisd`, `com.apple.geod`). Both runs ended within 40 minutes of their
start, at night, when macOS schedules these maintenance tasks. The v4
decode figure above therefore still stands only for the old controller.

Descriptive, from excluded attempts, not a result: three passes completed
before their block was excluded. Two quiet passes at 1024 tokens decoded at
9.6 tok/s, with the share falling from 81 % to 10 % and staying there: at 1024
tokens quiet regulates down to the floor on temperature alone, so the 24 tok/s
of v4 was indeed a start-up transient. One guarded pass with the fix decoded
at 6.8 tok/s (v4: 6.2 at 256 tokens), with three pauses (2.2-10.6 s, then two
of about 4 s during decode) and a decode share of 10-41 % (median 15 %). Its
share is now held by the temperature, not by a power cap. One pair is not a
measurement; the C3b question stays open until a run gets three valid blocks.

## Refusal and resume trials

Descriptive, outside the statistics, fresh guarded server per trial:
`mtp-stream`, `dflash-stream` (4096 -> 256 load request, then 512 -> 32
resume) and `stt` (two transcriptions). All three pass: load and resume
outcomes are `complete_identical` against the quiet reference, the server
stays alive, no silent truncation.

## C4: long context (what it measures)

C4 is not a thermal test. It is the E0 quantization question of
[quant-campagne-42bpw.md](archive/quant-campagne-42bpw.md) re-asked at long context: D
(4.200 bpw) against `u4ls` (4.501 bpw) at 64k, 128k and 256k prompts, with KV
bf16 and KV q8, 256 output tokens, ABBA (4 blocks at 64k/128k, 2 at 256k, so
the 256k cells have no CI). Ratios D / u4ls on medians:

| Context | KV | Decode ratio | Prefill-ms ratio | Peak GiB (u4ls / D) | E0 runtime |
|---|---|---:|---:|---:|---|
| 64k | bf16 | 0.89 | 1.02 | 24.1 / 27.3 | fail |
| 64k | q8 | 0.94 | 1.02 | 30.6 / 33.8 | fail |
| 128k | bf16 | 0.89 | 1.02 | 28.8 / 35.8 | fail |
| 128k | q8 | 0.89 | 1.02 | 41.4 / 48.5 | fail |
| 256k | bf16 | 0.78 | 1.01 | 52.2 / 56.6 | fail |
| 256k | q8 | 0.84 | 1.01 | 63.4 / 67.9 | fail |

D fails the E0 runtime criterion (decode >= 0.97 x u4ls) in all six cells,
prefill stays within the 1.10 limit. KV bf16 vs q8 output ids are identical in
5 of 6 model/context pairs (D at 64k differs). Nothing is enabled from C4.

Caveats, from the raw `time -l` and stderr of every pass:

- **D does not take the same host path.** Every D pass logs
  `cpu_weights_release embedding kept: Metal gather not byte-identical to the
  CPU`: D keeps its CPU embedding weights and gathers on the host, because
  the Metal gather is not byte-identical for its format. u4ls never logs
  this. D costs +4 to +16 s of user CPU per pass (median
  4.5/8.6/16.7 s against 0.5/0.7/1.0 s at 64k/128k/256k) and +2.4 to +8.7 GiB
  of resident memory. The comparison is not weights-only.
- **The deficit grows with context.** With KV bf16, D is slower by 3.1, 3.9
  and 9.4 ms per decoded token at 64k, 128k and 256k (medians). A fixed u3
  kernel cost would not grow with the KV length, so the 0.89 ratio is not
  shown to be a u3 kernel cost. The decode path is MTP, and the proposed and
  accepted draft counts were not logged, so a lower acceptance for D cannot be
  ruled out either.
- **The q8 > bf16 peak comes from the KV handoff.** The resident arena
  adopts the prefill KV buffers only in dense bf16 (`src/decode_resident/
  attention.rs`, the `existing` match in the full-attention state builder).
  With KV q8 it allocates new q8 buffers while the prefill's bf16 KV still
  exists, so both are counted at the peak. `time -l` gives only the
  high-water mark, so whether this lasts a moment or the whole decode is not
  established.
- **D at 64k.** Under KV bf16 and q8, D's ids are each deterministic across
  passes but differ from index 201 (0-based) on. This is consistent with a
  near-tie between two logits flipped by the KV rounding, but the margin was
  not dumped, so it is unconfirmed. The follow-up below confirms the
  near-tie.

### C4 follow-up: AR block and logit margin (Dec. 12)

Plan written before any reading (`c4/ar-plan.md`). Same frozen binary, side
wrappers, prompts and 256 output tokens as C4, with MTP off
(`SARAGOSSA_RUST_MTP_DECODE=0`) on both sides, one ABBA block per cell
(descriptive, no CI). Medians of decode ms per token:

| Context | KV | AR u4ls / D | AR ratio D / u4ls | MTP u4ls / D | MTP ratio D / u4ls |
|---|---|---:|---:|---:|---:|
| 64k | bf16 | 40.2 / 41.0 | 0.98 | 24.8 / 27.9 | 0.89 |
| 64k | q8 | 39.0 / 39.5 | 0.99 | 30.3 / 32.3 | 0.94 |
| 128k | bf16 | 49.1 / 49.4 | 0.99 | 29.9 / 33.7 | 0.89 |
| 128k | q8 | 47.5 / 48.0 | 0.99 | 41.5 / 46.5 | 0.89 |
| 256k | bf16 | 66.5 / 66.7 | 1.00 | 33.6 / 42.9 | 0.78 |
| 256k | q8 | 63.6 / 64.0 | 0.99 | 54.5 / 65.3 | 0.84 |

Without MTP, D is within 0.2-0.8 ms per token of u4ls (ratio 0.98-1.00) at
every context: the u3 kernels and D's host embedding path cost at most about
2 % of decode. The C4 deficit is a speculative-decoding cost. MTP speeds u4ls
up by 1.62x / 1.65x / 1.98x over AR at 64k / 128k / 256k (KV bf16), but D only
by 1.47x / 1.46x / 1.55x. D runs with the u4ls MTP sidecar, so its drafts are
accepted less often, and the gap widens with context. The draft counts are
still not logged in the CLI; this is inferred from the AR/MTP timings. ab.py
flagged the 64k q8 AR block for thermal throttling on two passes; its numbers
agree with the other cells but are the weakest of the table.

D at 64k, KV bf16, AR with the top-2 logits dumped at every step
(`SARAGOSSA_RUST_ORACLE_DUMP_LOGITS=2`): the AR ids equal the C4 MTP KV bf16
ids up to index 200. At index 201 the two best logits are token 13 (25.3422)
and token 318 (25.3381), a margin of 0.004. Those are exactly the two tokens
that KV bf16 (318) and KV q8 (13) emitted in C4. The same dump under KV q8
reproduces the C4 q8 ids in full, with a margin of 0.022 for token 13 at
that step. The KV bf16 / q8 divergence is
a near-tie, not a KV q8 error. Raw data: `c4/ar-cells/`, `c4/ar-margin/`,
`c4/ar_report.py`, `c4/margin_report.py`.

## Reproduce

Frozen inputs, `c3-results.json`:

- protocol/freeze sha256:
  `f43dc02773a6a25a65a708381428ff8e9b18487498cedac938b921a21818f2d0`
- run freeze sha256 (binary, weights, sources):
  `30dc51e892c54877910679ec54c07f2df83dd778f737e0a22f62177eb8288495`

Raw data is kept under
`~/.local/share/saragossa/campagnes/2026-12-09/thermique/` (`v4/`, `c4/`) and
is not part of the repository. The pilot is `c3_pilot.py`; the only command
difference between arms is `--power quiet` versus `--power guarded`.
