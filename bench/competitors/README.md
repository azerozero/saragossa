# Competitor bench — Qwen3.8-27B, batch 1, M5 Max

Harness for the saragossa / llama.cpp / mlx-lm / llmd bench. Protocol v4 sets
the rules; this directory runs them. Python stdlib, plus the MLX venv
(`tokenizers`, `jinja2`, `transformers`) for the prompts, the freeze and the analysis.

To compare two saragossa binaries or two sets of variables directly,
`python3 -I -B bench/ab.py run OUT --a BIN --b BIN --model-dir DIR
--prompt-tokens 4096 --max-tokens 256` offers ABBA blocks, the repeatable
`--env-a K=V` / `--env-b K=V` options and a resume of interrupted blocks.
This stdlib comparator does not depend on `local.env`. Run it under
`tools/gpulock.py run` (example in its docstring). `report OUT [--json]`
rereads the results without an engine; with no argument, only dummy
executables are tested. Codes 0/1/2/3 mean gain/loss/indistinct/invalid
on `--primary`, `decode_tok_s` by default. CIs require four blocks;
the conclusion covers the supplied prompts, with no proof of equivalence.

```sh
cp bench/competitors/local.env.example bench/competitors/local.env   # then fill in
VENV=models/mlxenv/bin/python
RUN=/path/to/run

bench/competitors/prepare_weights.sh                     # pure Q4_0 GGUF, Q4_K_M, Q4_0 MTP head
python3 -I bench/competitors/weights_report.py FILES… > "$RUN/weights.json"
$VENV -I bench/competitors/prompts.py build "$RUN/prompts"

bench/competitors/night.sh validate "$RUN"   # short trial, then reread
bench/competitors/night.sh 1 "$RUN"          # tuning, freeze, eval-S, eval-M
bench/competitors/night.sh 2 "$RUN"          # quality, sampled, 256k
```

Rerunning an interrupted night resumes it: plans already drawn are reused,
finished entries are skipped, and a written freeze is not redone.
Resume and analysis ignore, with a warning, a single truncated final JSON line
of `results.jsonl` that has no line ending. Any corruption in the middle of
the file stays fatal. Resume moves this fragment to `results.jsonl.partial-*`
before appending results; the analysis leaves the journal untouched.

Before night 1, the validation trial sets each engine's `usage_counts_eos`
in `matrix.json`: without this convention, no throughput is exact and the
freeze stops.

The freeze keeps the untuned default only if all repeats of all candidates
diverge **provably** from their admissible AR reference
(`greedy_identity == false`), with the other proofs true and an exact
throughput available. A missing identity, a missing or inadmissible
reference, or an approximate throughput stops the freeze; it is not a divergence.

`eval-S` uses three blocks of twelve disjoint prompts, i.e. 36 prompts seen
only once per configuration: six chats, three 4k Rust documents and three 4k
prose texts per block. `prompt_sets[block]` replaces the class's prompts for
all configurations of the block; its length must equal `blocks`. The first
set stays `chat-1..6`, `code4k-1..3`, `prose4k-1..3`. The other phases,
including `sampled-S` with the twelve historical prompts of class S, keep
their draws. The number of long generations goes from 60 to 36 per
configuration (×0.6), TTFT probes excluded.

The phase field `ttft_repeats` adds two eight-token probes for each 4k
document of the configurations `sar-ar`, `llq40-ar`, `llkm-ar`, `mlx-ar`
and `llmd-ar`, i.e. three TTFT observations with the long request. These
`ttft_only` requests run after all the entry's long requests, shuffled among
themselves, with distinct repeats and nonces, shared between paired ARs.
The AR median TTFT mixes long requests and probes. A probe failure cannot
discard an already measured long generation. They follow the same SSE path
and the same input, non-empty output and no-cache proofs. Their own budget
is checked: eight tokens suffice, and no proof requires them to produce the
400 tokens of normal generations.
They feed only the 4k TTFT, never throughput, generation latencies, greedy
identity or the freeze; they do not shorten L.
The admissibility diagnostics count them separately (`ttft_only`), without
flagging them as abnormally short or approximate generations.

The paired bootstrap recognizes prompts nested in blocks: it draws the
blocks with replacement, then the prompts of each drawn block, then their
keys with replacement. The historical crossed path keeps its draws exactly.
A mix of prompts specific to a single block and prompts present in several
blocks among the available pairs is explicitly rejected.
In a nested plan, the verdict stays "indistinct" unless the CI excludes 1 and
the gap from ratio 1 reaches 5%. With 3 blocks, the coverage measured by Monte
Carlo is 92–97% with no block effect, and 73–82% if the block effect is
comparable to the prompt effect: the tables flag "approximate CI (3 blocks)".
Missing pairs count only the keys planned for both configurations.

The new prose texts use the admissible wiki ranks 4 to 9: rank 3 stays
reserved for tuning, `wikicat` starts at 10. The self-test checks this
separation. The six new Rust files are distinct from the existing sources
and outside `core/src`, which is concatenated for the long context; `build`
rejects a Rust source that is too short before cutting it.

Prepare a **new run directory** for this plan: rebuild
`prompts/prompts.json` with `prompts.py build`, then regenerate
`prompts/expected.json` with `prompts.py expect` for each published plan,
short probes included. The content and id fingerprints are computed
from the local sources and tokenizers; no replacement value is supplied if
the wikitext corpus is missing. The published SHA-256 values of the corpus
stay unchanged. An old run keeps its plans, matrix and fingerprints.

| File | Role |
|---|---|
| `client.py` | one timed SSE request, HTTP/1.1 over a raw socket, raw fragments kept |
| `campaign.py` | autonomous campaign: freeze, interleaved queue, load gates, resume, `--dry-run` |
| `run_matrix.py` | `env`, `plan` (published seed), `run` (idempotent resume), `freeze` (selection rule), `reuse-freeze` (settings on the current protocol) |
| `matrix.json` | configurations, tuning grid, phases, neutral values and per-engine EOS convention |
| `prompts.py` | fresh prompts of length at most the target, expected fingerprints (blocking) |
| `launch_*.sh`, `paths.sh`, `config.py` | full command of each engine, local paths |
| `sensors.py` | one continuous macmon collector, raw journal and per-request aggregates |
| `budget.py` | time spent per phase, raw or gzip journal, in minutes |
| `memwatch.py` | `phys_footprint` and lifetime maximum (`proc_pid_rusage`), `vmmap`, `vm_stat` |
| `analyze.py` | admissibility, per-event counting, T1/T2/T3, paired bootstrap |
| `quality.py`, `quality_llama.sh` | corpus ids, perplexity under the `llama-perplexity` protocol, KL, `llama-bench` |

Self-tests: `client.py`, `run_matrix.py`, `analyze.py`, `results.py`, `memwatch.py` and
`weights_report.py` run with no argument (`python3 -I -B …`); `prompts.py`
checks its vectors and its disjoint sources on every run, and with no
argument prints the result of this self-test. These tests use the stdlib
and synthetic data, with no engine or model. The path variables of
`paths.sh` must be defined, even if the files are not opened.
The plan tests compare the historical fingerprints of the five other phases;
the analysis tests check the crossed result and random generator state,
the nested block effect, the rejection of the mix and the exclusion of probes from the freeze.

The campaign refuses to start or stops if `pmset` reports battery or
low-power mode; it resumes after correction. Power is checked before and
after loading, before each request outside the timing, and before `entry_done`.
Resume replays the whole interrupted entry and marks its earlier rows
`superseded`. The state is recorded in the environment, each load and the
`unload` row. A `pmset` read error is logged without blocking. Nights `2` and
`partial` also check power before the quality step and between its sub-steps
(ids, PPL/KL, llama-bench and MLX PPL). Unavailable infrastructure (busy
port, bind failures exhausted) stops the night with a nonzero code. An empty
plan is rejected.

A single `macmon pipe -i 1000` accompanies the whole `run`, pauses and
loads included. `sensors.jsonl` keeps its raw lines; measurements and warmups
receive start, maximum, end and mean CPU/GPU temperatures, median GPU
frequency, median GPU activity, mean system power, mean CPU usage
(macmon's raw `cpu_usage_pct`, a fraction) and the number of samples. Only
samples received during the request are aggregated. Sensor missing, stopped
or zero value: null field, with no campaign failure. One-off fan readings
nevertheless keep `rpm: 0` (fan stopped); only a missing value becomes null.
A request without samples has a zero counter and zero metrics. In a nested
plan without a comparable repeat, the analysis publishes the mean of the
requests' mean GPU temperatures and the median of their median GPU
frequencies, per block position.

Before each load, the GPU must show three distinct readings under
`busy_gpu_ratio` (0.2). The wait is bounded by `busy_wait_max_s` (300 s),
recorded in `busy_wait_s`; on expiry, `machine_busy` is true and the entry
continues. Without a usable activity sensor, the wait is skipped.
`cooldown_mode: fixed` keeps the historical wait. The optional `sensor` mode
waits at least `cooldown_min_s`, then for a real GPU temperature at or below
`cooldown_target_gpu_c` (45 °C), at most `cooldown_max_s` from the start
of the pause; without a temperature, it falls back to `fixed` behavior. These values
are in `matrix.json`. The `sensor` mode still has to be validated on mains power before
activation. `warmup_max_tokens`, optional in a class, sets its warmup
budget; when absent, the usual budget is kept.

For a changed checkpoint, reuse the settings of an old freeze in a
**new** run directory, rebuild its prompts and run:

```sh
export BENCH_MLX_CKPT=/path/to/the/checkpoint
python3 -I -B bench/competitors/run_matrix.py reuse-freeze "$RUN" "$OLD_FREEZE"
# Rebuild the new run's prompts before the night.
bench/competitors/night.sh partial "$RUN"
python3 -I -B bench/competitors/budget.py "$RUN"
```

`BENCH_MLX_CKPT` overrides the path shared by the saragossa and MLX launchers, the
prompts and the quality step; `environment()` records the effective path.
Without this variable, the current paths are used. `partial` requires
`matrix.frozen.json` with `phases.eval-S.prompt_sets`; an old protocol
is rejected with code 2. `reuse-freeze` takes only the `configs.*.slots`
filled in by `freeze`, on the current `matrix.json`, and records the SHA-256 of
the old freeze in `reuse_freeze_sha256`. A vanished configuration or frozen
slot is rejected, as is a destination that is already frozen. The current phases,
prompts and other parameters are kept. No setting is remeasured.
The night chains quality, `eval-S`, `sampled-S` and `eval-L-mlx` (sar-ar, sar-mtp, sar-dflash, mlx-ar). An old freeze
without this last phase takes the parameters of its `eval-L` phase for these
four configurations. The self-tests of `run_matrix.py` and `analyze.py` precede
every step of `night.sh`.

`budget.py` adds up pauses (busy wait included), loads, warmups, TTFT and
cache probes, prefill and generation of the long requests.
A request without an output event counts its whole duration as prefill and zero
as generation. It counts all attempts actually made, even those
replaced at resume; the total excludes costs with no recorded duration, notably stops
and HTTP proofs.

The tools `tools/quant/opt_quant.py` and `tools/quant/convert_ls.py` tune the
u4 gs64 quantization from a BF16 with a u4 checkpoint as template:
`VENV_PY -I -B tools/quant/convert_ls.py --src BF16 --template U4 --dst NEW`.
The destination must not exist; all BF16 keys are checked
before it is created. With no argument, their self-tests use the stdlib; the scalar oracle covers the shared tuning and negative
scales, without validating MLX tensor execution or running a conversion.
`sensors.py`, `budget.py` and `night_checks.py` also have a self-test with no
argument; the launchers are checked on copies with dummy executables.

## Autonomous campaign (one command, one night)

`campaign.py` runs the publication campaign and records raw measurements
and scheduling decisions. Run `python3 -I bench/competitors/campaign.py --self-test`
to check the harness with synthetic inputs. The campaign uses the Python
standard library except for tokenization, which runs offline in the mlx-lm
venv. The standalone campaign needs no `local.env`.
Set these environment variables for a shared installation. The defaults
below are relative to the checkout containing the script.

| Variable | Default | Contents |
|---|---|---|
| `MODELS` | `models/` | MLX checkpoints and drafters |
| `AI_MODEL` | `ai_model/` | GGUF, BF16 and Qwen4 u4 checkpoints |
| `EXT_ENGINES` | `ext-engines/` | competitor binaries and Python environments |
| `BENCH_SCRATCH` | `~/.cache/saragossa` | locks and busy flag |
| `SARAGOSSA_SRC` | `$BENCH_SCRATCH/campaign-src` | detached checkout for deferred builds |

If present, the full `local.env` above supplies `MODELS` and `AI_MODEL`.
`GPU_LOCK` and `BUILD_LOCK` override `gpu.lock` and `build.lock` under
`BENCH_SCRATCH`. Use the same lock paths as other jobs on the machine.

```sh
export BENCH_SCRATCH=/path/to/scratch   # contains gpu.lock and build.lock
export EXT_ENGINES=/path/to/ext-engines
export MODELS=/path/to/models AI_MODEL=/path/to/ai_model
python3 -I -B bench/competitors/campaign.py run "$BENCH_SCRATCH/campagne/nuit" --dry-run
python3 -I -B bench/competitors/campaign.py run "$BENCH_SCRATCH/campagne/nuit"
```

- **Startup**: builds `origin/main` in the detached worktree
  `$SARAGOSSA_SRC` under `build.lock` (`--saragossa-bin` for
  an existing binary), cuts the prompts of target length 512/4096/16384/32768 tokens (template and nonce
  included, see `prompts` in the freeze for actual lengths), computes the SHA-256 of the weights, then writes
  `freeze.json`: frozen plan, commits, versions, source and settings of each
  engine, binaries, hardware, macOS. `--extended-lengths` adds 1024 and 8192.
  Use `--lengths` for a custom list and `--models` or `--configs` for a subset.
  The 36,864-token context leaves space for 256 output tokens at 32k.
  Lists with a maximum of 16,384 or less keep the previous 20,480-token context.
- **Repetitions** default to two per configuration. A third runs at all lengths
  if either final attempt carries `thermal_timeout` or `missing_sensor`, even
  when the measurements agree. A third also runs if a pair has only one
  usable measurement or if the larger value exceeds the smaller by more than
  3% for prefill tok/s, decode tok/s or TTFT at any length.
  Failed loads, crashes and integrity failures can leave a pair
  incomplete. Interrupted entries wait for resume. The journal records
  triggers and missing comparisons in `repeat_decision`. `--reps N` fixes
  the count and disables adaptive repeats.
- **Reporting** uses the **median** of valid final attempts for each model,
  configuration, prompt length and metric. Include **n** and **min–max**
  in every cell. Never report a best-of result. Flag or exclude measurements
  marked `thermal_timeout` or `missing_sensor`. Use server rates when all valid
  repeats in the cell report them. Otherwise prefill uses prompt tokens
  divided by TTFT and decode uses completion tokens minus one divided by
  the interval between first and last nonempty output events. TTFT starts
  at request send and ends at the first such event.
- **Order** follows a round-robin per model, reversing configurations on
  alternate passes (ABBA). Conditional thirds are interleaved into the
  return pass, with one intervening entry where possible. For one or two
  configurations the third repeats still come last. Prompt lengths rotate in a
  Latin square. For an even number of lengths, each pair of passes mirrors
  the request positions, so 32k runs last and then first by default.
  Competitors go before saragossa unless `--interleave` is set.
  With `--saragossa-bin`, the campaign reads the embedded Git SHA
  without executing the binary.
  Dirty, unknown or ambiguous revisions fail preflight. The optional
  `--saragossa-commit` checks the SHA or a prefix of at least seven hex digits.
  Each entry includes one load, one uncounted warmup and one 256-token
  request per length.
- **Gates** hold `tools/gpulock.py` for the campaign (priority 2) and set
  `bench-en-cours`. Before each measured request, the campaign waits without
  a time limit for loadavg < 2 and no other process above 50% CPU. It
  records thermal state and memory pressure at request boundaries.
- **Cooldown** applies between entries. Set `--cooldown MIN_S MAX_S TARGET_C`
  (default `0 300 50`). After the minimum, the campaign can proceed as soon
  as it has two consecutive samples with both CPU and GPU at or below
  the target and nominal thermal pressure (0). Nominal pressure alone
  cannot establish that the machine is cool. Samples are five seconds
  apart, or back to back with a zero ceiling.
  - The journal records `stable` when both samples pass. A hot, missing
    or non-nominal reading resets the count.
  - A complete sample includes both temperatures and thermal pressure.
    If no complete sample arrives during the cooldown, the campaign waits
    `min(max(MIN_S, 45), MAX_S)` seconds, records `missing_sensor` and
    proceeds. It warns once at preflight or on the first such blind wait.
  - After any complete sample, even a hot one, later gaps only reset the
    streak. If the campaign reaches `MAX_S` without two consecutive cool
    samples, it records `timeout` and proceeds.
  - A blind wait sets `missing_sensor: true` and a timeout sets
    `thermal_timeout: true` on the cooldown and all rows of the following
    attempt, including each `measure`. In `summary.json`, each flag counts
    final entries once regardless of prompt count. Entry status and response
    integrity checks remain independent.
- **Watchdog**: load timeout (40 min), absolute per-request timeout
  (30 min), `SIGALRM` as a safety net. Only servers launched by the campaign and
  their descendants are stopped, including on SIGINT/SIGTERM/SIGHUP.
- **Resume**: rerun the same command. `journal.jsonl` is append-only;
  a closed entry (`entry_done`) is skipped, an interrupted entry is
  replayed with a new `attempt`. Two load failures of the same
  configuration skip its remaining repeats. A truncated last line is moved to
  `journal.jsonl.partial-*`; a broken line inside the journal refuses the
  resume (exit 2) and names the file and line.
- **Data**: `RUN_DIR/freeze.json`, `journal.jsonl` (loads, warmups,
  measurements with timestamped SSE events, integrity proofs, gates),
  `prompts/<model>.json`, `logs/` (server output), then `summary.json`
  and `DONE`. Missing or unequal reported prompt counts fail integrity
  and count toward both `measures_failed` and `prompt_token_mismatches`.
  The freeze, journal and harness launch lines use `~`, `$REPO` and
  `$RUN_DIR` for the home, checkout and run directories. Resume restores
  the paths. Imported load logs are an exception (see below).
  Keep the hash cache, tokenizer views and raw engine logs private.
- **`--dry-run`** checks file presence, executable hashes, Python package
  metadata, tokenization and port availability. It writes the plan and an
  estimate in `freeze-dryrun.json`. It never executes a server binary, imports
  MLX, loads weights or takes a GPU lock. It exits 2 for an empty plan or
  any selected row with a missing or invalid input, even if other rows
  are runnable. Those rows carry `preflight_error: true`. Design exclusions
  have an `unsupported` reason and do not invalidate a nonempty plan.
  Real runs apply the same check before hashing weights or taking the lock.

Engines under `$EXT_ENGINES` (override with `--engines-dir`) include
llama.cpp b13590 (`a803b44ea`), mlx-lm 0.32.2 (`mlx-ar`) and
mlx-vlm 0.8.5 (transformers 5.27.1). Both venvs use MLX 0.33.0.
The Qwen3 4-bit `mlx-mtp` and `mlx-dflash` rows use drafters prepared in
`ext-engines/mlx-vlm/drafters/` by `mlx_vlm.convert` and `mlx_vlm.split_mtp`,
with the recipe in `SOURCES`. Other supported installations include llmd 20261114.0,
Ollama 0.40.16 (`ollama serve` started and stopped by the campaign, models created
from the local GGUFs in an isolated `OLLAMA_MODELS`), mistral.rs 0.9.5.
The source of each setting is written in `freeze.json`.

### December runs

Build once in a clean checkout to interleave all engines. Set the paths
above first. These examples use the default temperature gates.
Use a fresh directory when changing the plan or adding
weights. Run each command with `--dry-run` first and inspect the freeze
before removing that flag for measurements.

```sh
build_campaign_binary() {
  changes=$(git status --porcelain --untracked-files=no) || return 2
  if [ -n "$changes" ]; then
    echo "Commit or restore tracked changes before building" >&2
    return 2
  fi
  rev=$(git rev-parse HEAD) || return 2
  cargo build --release --bin saragossa
}
run_campaign() {
  run_dir=$1
  model=$2
  shift 2
  python3 -I -B bench/competitors/campaign.py run "$run_dir" --models "$model" \
    --saragossa-bin target/release/saragossa --saragossa-commit "$rev" \
    --interleave "$@"
}
if build_campaign_binary; then
  run_campaign .tmp/dec-qwen4 qwen4-35b-a3b --dry-run
  run_campaign .tmp/dec-27b 27b-4bit --dry-run
fi
```

Without a Qwen4 DFlash GGUF, the first preflight exits 2. To measure the
remaining supported rows, use a fresh directory and select them explicitly.

```sh
run_campaign .tmp/dec-qwen4-subset qwen4-35b-a3b --dry-run \
  --configs sar-ar sar-mtp sar-dflash llama-ar llama-mtp mlx-vlm-ar mlx-mtp
```

To rerun saragossa and keep the previous llama.cpp measurements, include
both in the new selection. Point `--reuse` at a local run with its original
prompts, `freeze.json` and `journal.jsonl`. Use a fresh output directory.
The example assumes the u4 conversion is complete.

```sh
run_campaign .tmp/qwen4-refresh qwen4-35b-a3b --dry-run \
  --reuse .tmp/dec-qwen4-subset --reuse-configs llama-ar llama-mtp \
  --configs llama-ar llama-mtp sar-ar sar-mtp sar-dflash sar-u4-ar sar-u4-mtp sar-u4-dflash
```

By default `--reuse` takes the selected competitor configurations shared
with the previous run. `--reuse-configs` limits the import to named rows.
Saragossa and new rows run locally. For each selected model, even a dry
run seeds `RUN_DIR/prompts/<model>.json` from the previous run after
checking the content hashes and token counts against its freeze.
`--prompt-source` is ignored, so edits to the Rust sources do not change
the inputs. Missing source prompts or conflicting cached prompts stop reuse.

Hardware, OS, power mode (`mode_raw` and `low_power`), protocol, launch
settings, engine binary and model files must match. Each reused engine's
`harness_sha256` covers the request body shape, dialect options and headers.
The dry run defers weight hashes and server version probes to the real run.
Match the original set of `--lengths`, `--reps`, `--cooldown` and interleaving
settings. Reuse matches each configuration, model, length and repetition
once, regardless of scheduling order. Entry IDs still determine the request
nonces. A 32k plan needs fresh measurements because the length set and
context size (20,480 versus 36,864) both change.

Older freezes without `harness_sha256` are refused by default. Review the
request settings at the old `repo_commit` before passing
`--accept-legacy-harness`. This flag only accepts an absent hash. A recorded
hash mismatch still stops reuse. To check a three-repeat llama.cpp b13590
run that used the earlier cooldown settings, use a fresh directory and
the original engine and model paths.

```sh
python3 -I -B bench/competitors/campaign.py run .tmp/qwen4-legacy-check --dry-run \
  --models qwen4-35b-a3b --configs llama-ar llama-mtp llama-dflash \
  --lengths 512 4096 16384 --reps 3 --cooldown 90 600 50 \
  --reuse .tmp/dec3-qwen4-llama --accept-legacy-harness
```

Inspect `reuse.legacy_harness_accepted` in `freeze-dryrun.json`. Each
exception identifies the model, configuration, engine, source freeze,
and old and new repository commits and harness hashes. The absent hash
is `null`. A real import records the same decisions as
`legacy_harness_accepted` events in `journal.jsonl` and a list under that
name in `summary.json`.

Only successful final attempts with a complete set of valid measurements
are copied. The new journal marks them with the source freeze SHA-256 in
`reused_from`. Imported `load.log` fields retain absolute paths to the
original run's logs. Keep those paths private when sharing results.
Resume checks the imported journal prefix against the new freeze.
`summary.json` counts imported entries in `entries_reused`.

Two settings remain **unverified at 32k**. llama.cpp DFlash sets the
target context with `-c` and leaves the draft context (`-cd`) at its
default. llmd keeps the existing GPU/cache memory fractions of 0.5/0.5
for NVFP4 and 0.85/0.3 for BF16. A dry run cannot establish that the draft
context or cache allocation will accommodate a full 32k request.

For a 27B installation limited to saragossa, llama.cpp and mlx-lm, make the
smaller comparison explicit with `--configs sar-ar sar-mtp sar-dflash
llama-ar llama-mtp llama-dflash mlx-ar`. The full 27B plan also requires
Ollama, llmd, mistral.rs and the two converted mlx-vlm drafters.

`qwen4-35b-a3b` uses `$MODELS/Qwen4-35B-A3B-oQ4e-mtp` (`qwen4_moe`, 40
layers). Qwen3.8-Flash-Next (`qwen4_exp`, 48 layers) has different weights
and an incompatible MTP head.

- `sar-ar`, `sar-mtp` and `sar-dflash` use one Metal engine and explicit
  `serve --speculation` modes. Greedy MTP uses the server default of one
  draft token. DFlash requires `$MODELS/Qwen4-35B-A3B-DFlash2`.
- `sar-u4-ar`, `sar-u4-mtp` and `sar-u4-dflash` target an approximate
  iso-bytes comparison with llama.cpp's mixed Q4_0 GGUF using the Qwen4
  4-bit affine LeastSquares conversion at `$AI_MODEL/Qwen4-35B-A3B-u4`
  from `$AI_MODEL/Qwen4-35B-A3B-BF16` (`Qwen/Qwen4-35B-A3B`).
  The manifest uses `format=saragossa-convert-hf/1`,
  `recipe=qwen4-moe-bf16-routing-v1`, `bits=4`, `fit=LeastSquares`,
  `ls_revision=1`, `keep_8bit=[]` and `keep_bf16=[]`, with no `bits_for`
  or `imatrix_sha256`. The tokenizer records `file=tiktoken.model`, its
  `sha256` and the `config_sha256` of `tokenizer_config.json`.
  The recipe keeps `mlp.gate`, `mlp.shared_expert_gate` and
  `self_attn.indexer.index_qk_proj` in BF16 throughout the trunk and MTP.
  In llama.cpp `3f463db4e`, see `src/llama-quant.cpp:292-305,359,370-372`,
  `src/models/qwen4exp.cpp:301-306,326-330`, `conversion/base.py:1235-1245` and
  `conversion/qwen4exp.py:203-207,224-229`. The indexer splits into
  two excluded projections. DeltaNet's 2-D `in_proj_a/b` remain quantized.
  Preflight checks the pinned tokenizer and source config hashes and compares
  the source index SHA-256 with the BF16 index when present. All hashes
  cover the original file bytes. The freeze records the manifest identity
  in `engines.saragossa.qwen4_u4_conversion`. Preflight rejects Qwen3.6
  conversions even when they have 40 layers and an MTP head.
- `mlx-vlm-ar` and `mlx-mtp` use the same local checkpoint. The latter
  passes it again as `--draft-model` for the native MTP splitter. mlx-lm
  0.32.2 lacks the Qwen4 loader, so `mlx-ar` is unsupported.
- `llama-ar` and `llama-mtp` use
  `$AI_MODEL/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_0.gguf`.
  The [pinned model card](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/blob/beca70cfdea28322e3ed11e224848936fb0ccfc6/README.md)
  documents llama.cpp b12969 imatrix quantization at 4.57 bits per weight.
  The file mixes 383 Q4_0, 94 Q8_0, 60 Q5_0 and 24 BF16 tensors with
  other types. The freeze records the full histogram, the bundled NextN
  head and both template SHA-256 values. `--chat-template-file` overrides
  the embedded template. The harness checks the final tensor extent before
  scheduling and verifies the file against the pinned LFS SHA-256 at freeze.
- `llama-mtp` follows the [MTP instructions](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/blob/beca70cfdea28322e3ed11e224848936fb0ccfc6/README.md#mtp)
  with `--spec-type draft-mtp` and the default depth. To compare the 27B
  night1 setting, add `--configs llama-mtp llama-mtp-n1` in a fresh run.
  Only the second row sets `--spec-draft-n-max 1`.
- `mlx-dflash` checks the converted `Qwen4-35B-A3B-DFlash2-4bit` under
  `$EXT_ENGINES/mlx-vlm/drafters/`, then the local BF16 drafter. Its target
  dimensions and layer indices match, but mlx-vlm 0.8.5 rejects the BF16
  drafter's causal blocks in `DFlash2Config.validate`.
- `llama-dflash` needs a separate Qwen4 DFlash GGUF at
  `$AI_MODEL/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf`
  for [`--spec-type draft-dflash`](https://github.com/ggml-org/llama.cpp/blob/b13590/common/speculative.cpp)
  and `--spec-draft-model`. The bundled NextN head serves MTP only.
  A missing or invalid draft fails preflight even if other rows can run.
  The draft is converted to BF16 at `6d44fea`. When the draft on disk has
  the recorded output hash, the freeze keeps the command in
  `engines.llama.qwen4_dflash_conversion`; another draft, or a subset
  without `llama-dflash`, stands on its own. The dry-run freeze always
  lists it.
  `DFLASH_TARGET` holds the Qwen4 `config.json` of target snapshot
  `c93e56b` and a `tokenizer-compat/` folder, since the oQ4e MLX export
  ships no Hugging Face tokenizer. `7b923e60a` fails: its converter breaks
  in `conversion/qwen4exp.py:64` and its runtime lacks
  `target_feature_tap`. `SARAGOSSA_ROOT` and `LLAMA_CPP` are the two
  checkout roots. The harness never downloads a model.

The oQ4e export ships a tiktoken vocabulary and a Python chat encoder.
`qwen4_tokenizer.py` builds a fast tokenizer and a single-user, thinking-off
Jinja template under the run directory. The mlx-vlm directory contains
symlinks to the original shards. Keep it local and exclude it from published
results. The template follows `src/qwen4_tokenizer/chat.rs` for this request
shape only.
