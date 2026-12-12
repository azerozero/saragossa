# MTP orchestration refactoring

Review of December 1, 2026, reference `a7ecf8b` (0.3.41).
Scope: `generate_greedy_mtp_core` and its output contracts. The kernels,
the numerical verifier, the public options and their defaults are unchanged.

After the pause was lifted: **seven GPU oracles pass, one also fails on the
unrefactored reference**. Validation of the bf16 fallback therefore stays open.
The detailed summary is at the end of this document.

## BF16 test rework on December 2

Reading `prepare_mtp_decode` and `ensure_cold_prefill_kv_fits` shows that the
fallback, after the bf16 prefixes are dropped, repeats a memory check for its
cold prefill. The test required a bf16 prefix on every probe call and set a
1-byte ceiling: it also forbade the fallback it was meant to check. This
inconsistency exists in the test on the initial base.

The fixture now uses the K/V budget computed for the prompt, simulates a
footprint at the ceiling while the bf16 prefixes are published, then released
after they are dropped, and records the observed formats. The probe forces the
refusal even if the arena can adopt its K/V without copying them.
The assertions require one check after the bf16 seed, then checks after the
prefixes are dropped, without re-emitting the first token. The comparisons of
caches, states, tokens and streaming are kept. No production path or tolerance
is changed by this test fix.

**The fixed GPU test has not been run yet: GPU measurements are paused.**
Compiling is not enough to call it passing. The historical GPU summary stays
at seven passes and one failure; its record is not rewritten.

Formatting, Clippy on all targets and features, and compilation of the fixed
fixture pass. The four CPU orchestration tests were also replayed successfully
during this rework.
[Preparation evidence](data/mtp-bf16-fixture-preparation-2026-12-02.json).

## Split

The central function goes from 778 to 333 lines, comments included.
The total size grows with the explicit interfaces and the tests; this change
aims at separating responsibilities, not at reducing the line count overall or
at raising throughput.

| Module | Responsibility |
|---|---|
| [mtp.rs](../../src/decoder/generation/mtp.rs) | Validation, lifetime of the request guard, cycle choice, streaming and final statistics |
| [prefill.rs](../../src/decoder/generation/mtp/prefill.rs) | Prefill, early first token, resident cache setup or f32 fallback |
| [resident.rs](../../src/decoder/generation/mtp/resident.rs) | Execution and commit of the fused D1/D2 cycles and of the GPU block |
| [general.rs](../../src/decoder/generation/mtp/general.rs) | Draft, verification, history restore and bonus token |

`MtpDecodeState` carries the progress between cycles. `MtpCycle` describes the
chosen step. The general path consumes the final state before its CPU
materialization: no old CPU copy can serve as a fallback. The leases of the
final state are destroyed before the caches.

## Targeted code audit

Method `cli-audit-code`. The affected bodies were read in full, in slices, to
follow every `break`, `continue` and callback. The rest of the decoder was not
re-audited exhaustively.

Indicative CQI of the modified scope: **7.87/10**, weighted calculation below.
This structural assessment is neither a GPU validation nor an approval for
production. Debt in hours is not estimated.

| Dimension | Weight | Score /1 | Evidence or limit |
|---|---:|---:|---|
| C1 Naming | 8 | 0.85 | Named steps; `pending` and history still require knowing the protocol |
| C2 Functions | 12 | 0.55 | Central loop 333 lines; general path 233 lines, both still long |
| C3 Modules | 10 | 0.80 | Four files of 100 to 436 lines, each tied to one MTP step |
| C4 Duplication | 8 | 0.80 | Explicit shared state; emission during D1/D2 still similar |
| C5 Errors | 10 | 0.90 | Propagation through `Result`, offset calculations checked, input errors tested |
| C6 Types | 8 | 0.85 | Typed fused result; immutable cycle context; Clippy all features |
| C7 Comments | 5 | 0.80 | D2 to D1 invariants, CPU fallback, reentrant callback and destruction order |
| C8 Tests | 12 | 0.80 | Five CPU tests added; seven GPU oracles pass, bf16 fallback not validated |
| C9 Validation | 10 | 0.85 | Sidecar, depth and prompt checked before generation; no new external input |
| C10 State | 7 | 0.75 | State owned by the request; runtime flags remain an implicit dependency |
| C11 Control | 5 | 0.65 | Explicit dispatch; many selection conditions still present |
| C12 Dependencies | 5 | 0.90 | No dependency added; private decoder helpers |

Findings:

- **Tier 2, medium confidence, Long Method**: the initial mix of prefill,
  compute, commit and streaming is separated. The central loop and the general
  path remain long. A further split must isolate a real responsibility without
  multiplying parameters or shortening the guards.
- **Tier 3, high confidence, bf16 fallback proof incomplete**: the test
  `mtp_bf16_post_seed_refusal_rebuilds_f32_and_streams_once` fails in its
  memory-guard probe, which expects a prefix with bf16 MTP history
  (`src/decoder/tests.rs:7253`). The reference binary fails on the same
  assertion (`:7251`). The logs and a reading of the test place the failure
  before entry into the refactored loop. This check rules out blaming the
  extraction for the failure, but does not validate the rest of the test. The
  probe's cause must be isolated and this contract replayed before the path is
  declared validated.

## Xray: invariants of the extraction

Map `XR-MTP-ORCHESTRATION`, structural refactoring, no measured gain.
The flow stays: prefill, first token, cycle choice, draft/verification,
history commit, emission of committed tokens.

| Invariant | Risk avoided | Check |
|---|---|---|
| History guard active until generation exits | Fresh/committed switch mid-request | Guard kept in the central loop; static review |
| Same order of draws and computations | Drift in sampled tokens | Before/after comparison of 12 cases; four CPU snapshots kept in the tests |
| Cancellation before the cycle output is committed | Tokens returned after cancellation, or duplicated | CPU cancellations and real streaming oracle, D1/D2 configurations, deferred emission and lookup |
| D2 pending flushed before adaptive D1 | Resident history shorter than the tracked offset | D1 body kept; GPU transition oracle still required |
| Resident state consumed for the fallback | Use of a stale CPU state | `into_cpu()` kept at the start of the general path |
| Statistics and stop-sequence truncation kept separate | Confusing verified tokens with emitted tokens | Stop-sequence and counter tests; operation order kept |

A normalized lexical comparison of the D1/D2 bodies and the general path finds
the same operations, after adapting the state accesses and the orchestration
returns. This checks the extraction. It is not proof of GPU behavior. No
addition order or numerical threshold is changed.

## Targeted test audit

Method `cli-audit-test`, scope limited to the orchestration. Five new
component tests in [mtp_generation_tests.rs](../../src/decoder/mtp_generation_tests.rs),
with no external weights: 60 greedy combinations (prompts, budgets, depths),
cancellations, stop tokens, stop sequences, reentrancy, rejection of invalid
inputs, warm cache and 12 sampled combinations. Four snapshots pin outputs and
counters of the CPU reference. The existing resident oracles are in
[tests.rs](../../src/decoder/tests.rs).

| Dimension | Weight | Score /4 | Evidence or limit |
|---|---:|---:|---|
| D1 Scope | 7 | 4 | CPU, resident and real model distinguished |
| D2 Techniques | 12 | 3 | Bounds 0/1/2, depth above the budget, partitions and transitions |
| D3 Levels | 7 | 3 | Fast CPU components and existing GPU oracles; overall pyramid not assessed |
| D4 Traceability | 11 | 3 | Invariant table; no instrumented coverage claimed |
| D5 Negative cases | 8 | 3 | Invalid inputs and cancellation; no Metal fault injection |
| D6 Non-functional | 9 | 1 | No new throughput, memory or latency measurement |
| D7 Risks | 7 | 3 | Draws, streaming, history and leases identified |
| D8 Automation | 9 | 3 | Ordinary tests, snapshots and GPU oracles; no regression measurement for the refactoring yet |
| D9 CI | 7 | 3 | `rust.yml` runs the CPU tests and all features; no remote CI run here |
| D10 Exit criteria | 5 | 3 | Explicit local gates; bf16 contract still not validated |
| D11 Exploration | 5 | 1 | Targeted review, no formal exploratory campaign |
| D12 Data | 5 | 3 | Local deterministic fixture and 27B oracles; one bf16 path remains unvalidated |
| D13 Drift | 8 | 2 | Snapshots and AR oracle; no mutation score measured on this diff |

Weighted score: **67.75/100**, useful CPU protection but incomplete
operational validation. No organizational TMMi level is assigned. The old need
for Metal or weights to run the full loop tests is reduced by this fixture; it
does not replace the GPU oracles.

## Local validation

- `cargo fmt --all -- --check`.
- `cargo clippy --all-targets --all-features -- -D warnings`.
- `cargo build`; three pre-existing warnings in `serve/relay.rs`.
- Library suite without Metal, features `devtools,serve,stt,tts`:
  **712 passed, 50 ignored**.
- The first four CPU tests also pass with the original body `a7ecf8b`; the
  12 sampled outputs and their counters are identical.
- `cycle` history: the four orchestration tests pass. The default-mode
  snapshot is excluded from this check, because it pins a different contract.
- All-features build: the four orchestration tests pass with their CPU model,
  which also exercises the fallback compiled with Metal, without running the
  fused cycles on a GPU device.

## GPU validation after the pause was lifted

Sequential run under the GPU lock, on the refactored code, with no tolerance
widened and with mandatory Metal/real-model preconditions:

| Test | Result |
|---|---|
| `mtp_d1_resident_state_lease_survives_pool_reuse` | Pass |
| `mtp_fixed_depths_match_ar_synthetic` | Pass: depths 1 to 4, acceptances and rejections |
| `mtp_bf16_post_seed_refusal_rebuilds_f32_and_streams_once` | Fail; same assertion on the original binary |
| `mtp_d1_resident_hidden_oracle_matches_ar` | Pass: 64 tokens identical to AR, resident states on/off |
| `mtp_gpu_block_d2_and_capacity_fallback_without_mutation` | Pass |
| `mtp_early_first_token_streams_once_and_stops_real_model` | Pass |
| `mtp_sampled_matches_ar_at_low_temperature_real_model` | Pass |
| `mtp_stop_sequences_match_ar_real_model` | Pass: 33 positions, default/D1/D2/deferred emission/lookup/fresh, then sampled |

The D1 oracle checks 33 proposals, 30 acceptances and three rejections, with
the expected hidden transfers: `(66, 33)` off and `(0, 1)` on. The real oracles
use the local 4-bit 27B. The loader emits a pre-tokenizer regex warning; no
asset was changed.

Fingerprints of the binary and sources, settings, results and reference check:
[GPU record](data/mtp-gpu-validation-2026-12-01.json). No test passed through a
missing-precondition return. The summary stays at **seven passes and one
failure**, not a complete validation of the bf16 fallback.

These runs check correctness. They do not measure throughput regression of
this refactoring. The reg4 ABBA is a separate experiment on the kernel
prototype branch; no default performance setting is changed here.
