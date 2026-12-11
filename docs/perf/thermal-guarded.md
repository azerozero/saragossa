# Guarded thermal mode: measured cost (Dec. 9-11, 2026)

Model: Qwen3.8-27B-4bit, on an M5 Max. This measures the opt-in
`--power guarded` mode (PR #439) against `--power quiet`.

## Conclusion

Guarded mode trades about 70 % of the decode speed for less time above the
temperature target, with identical outputs. It stays opt-in; no default
changes.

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

Reading: the guard does not keep the GPU under the target (both arms peak near
79 °C); it shortens the time spent above it, by pausing Metal submissions (50 s
in total) and by running slower the rest of the time. The cost shows up in
decode, prefill and TTFT alike.

Before this run: v1 and v2 each stopped at 0/3 valid blocks (our own shader
compiler counted as foreign; monitoring noise). The first v4 attempt
(`v4/attempt1/`) stopped at 1/3 valid blocks, foreign CPU from other jobs; its
single block (-71.8 % decode, no CI) agrees with the second attempt.

## Refusal and resume trials

Descriptive, outside the statistics, fresh guarded server per trial:
`mtp-stream`, `dflash-stream` (4096 -> 256 load request, then 512 -> 32
resume) and `stt` (two transcriptions). All three pass: load and resume
outcomes are `complete_identical` against the quiet reference, the server
stays alive, no silent truncation.

## C4: long context (what it measures)

C4 is not a thermal test. It is the E0 quantization question of
[quant-campagne-42bpw.md](quant-campagne-42bpw.md) re-asked at long context: D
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
prefill stays within the 1.10 limit. The q8 cells show a lower peak-memory
reading than bf16 in none of them (q8 is higher here); this is the raw
`time -l` figure, and the cause was not investigated. KV bf16 vs q8 output ids
are identical in 5 of 6 model/context pairs (D at 64k differs). Nothing is
enabled from C4.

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
