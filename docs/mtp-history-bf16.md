# Shared bf16 MTP history

The committed seeding keeps its 1024-row blocks, its norms, projections and
f32 RoPE. Only its output changes: each block is converted with the same
`bfloat(input[i])` as the resident KV seeding. The final bf16 buffer reserves
`prompt + max_new_tokens + draft_headroom` rows; the f32 scratch buffers stay
bounded to the block. At 261,000 tokens and `kv_dim=1024`, the old f32
history took 2,138,103,808 bytes (K and V, `prompt - 1` rows).

The prefix cache shares the immutable segments. The MTP setup adopts their
buffers with the same exclusive claim as the trunk, without rewriting the
prefix. Insufficient capacity, a truncated view, another writer or storage
that cannot be adopted (notably an owned disk snapshot) lead to a copy.
Extensions add bf16 segments; the arena can adopt the first segment and seed
only the tail when its reserve is enough.

The f32 contract stays the default: CPU, resident disabled, unsupported head,
sampling without resident, or `SARAGOSSA_RUST_KV_BF16=0`. A bf16 entry is not
reused by a draft that requires f32. If the setup refuses resident after the
bf16 seeding, prefill is replayed in f32 without re-emitting the first token.
Refusing to copy under a busy claim follows the same fallback as the trunk.
The states already installed, the local history and the bf16 entries of the
prefix cache are released before rebuilding; the rebuilt final state goes with
the new f32 history. This fallback can cost a second prefill. It does not
recover the bits lost by widening. The snapshot key includes the storage
contract version; the f32/bf16 blob formats are unchanged.

An old f32 entry stays usable in resident bf16 by copy. The maximum gain
applies to the integrated bf16 seeding with adoption; it does not apply to
fallback copies, nor to readers that still hold an old allocation. The append
oracle keeps its separate allocation when enabled.

## Checks without GPU

All commands stay offline. The full suite contains Metal tests that are not
ignored: `--no-run` compiles everything, and the command with `--exact` runs
only the identified CPU tests.

```sh
rtk proxy taskpolicy -b env CARGO_NET_OFFLINE=true cargo fmt --all -- --check
rtk proxy taskpolicy -b env CARGO_NET_OFFLINE=true cargo clippy --all-targets --all-features -- -D warnings
rtk proxy taskpolicy -b env CARGO_NET_OFFLINE=true cargo build
rtk proxy taskpolicy -b env CARGO_NET_OFFLINE=true cargo test --all-features --lib --no-run
rtk proxy taskpolicy -b env CARGO_NET_OFFLINE=true cargo test --all-features --lib -- --exact \
  decoder::mtp_history::tests::storage_scope_restores_and_rejects_rounded_history_for_f32 \
  decoder::tests::mtp_bf16_prefix_compatibility_and_shared_accounting_cpu \
  decoder::tests::mtp_f32_fallback_discards_all_bf16_prefix_references_cpu \
  decoder::state_snapshot::tests::roundtrip_and_reject_corruption_without_weights \
  decoder::kv_rows::tests::compact_snapshot_preserves_mixed_rows_and_base_without_reserve \
  decoder::kv_rows::tests::snapshot_shares_prefix_and_truncate_copies_only_split_segment \
  decoder::kv_rows::tests::bf16_segments_widen_count_two_bytes_and_stay_unrounded_on_append \
  decoder::tests::prefix_cache_byte_cap_counts_shared_segments_once \
  decoder::tests::prefix_cache_put_exact_replacement_keeps_metadata \
  decoder::tests::prefix_cache_extends_append_suffix_with_batched_prefill
```

## Metal validations to run explicitly

These tests are ignored by default. The first two open no weights: they
compare the bf16 bytes of the new seeding against the old f32 history seeded
into a bf16 arena, and check allocation identity and the copy fallback under
contention. They cover unaligned chunks, the 903-row tail and the private
scratch buffers.

```sh
rtk proxy taskpolicy -b env CARGO_NET_OFFLINE=true cargo test --all-features --lib \
  metal_backend::prefill::tests::mtp_seed_bf16_streamed_bit_exact_and_adopted \
  -- --ignored --exact --nocapture
rtk proxy taskpolicy -b env CARGO_NET_OFFLINE=true cargo test --all-features --lib \
  metal_backend::prefill::tests::mtp_seed_bf16_streamed_32768_bit_exact \
  -- --ignored --exact --nocapture
rtk proxy taskpolicy -b env CARGO_NET_OFFLINE=true \
  SARAGOSSA_RUST_MTP_HISTORY=committed SARAGOSSA_RUST_PREFIX_CACHE=1 \
  SARAGOSSA_RUST_DECODE_RESIDENT_FULL=1 SARAGOSSA_RUST_KV_BF16=1 \
  SARAGOSSA_RUST_MTP_LOOKUP_DRAFT=0 SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH=0 \
  cargo test --all-features --lib \
  decoder::tests::mtp_bf16_history_generation_adoption_and_f32_fallback \
  -- --ignored --exact --nocapture
```

The third test uses a synthetic model: cold AR/MTP D1/D2 ids, exact prefix
and extension, buffers shared with the cache, exclusive write, concurrent copy
and refusal of a bf16 prefix when returning to forced f32.

The next two tests cover the refusal after bf16 seeding: busy MTP claim with
an exhausted copy budget and trunk cleanup; f32 rebuild cold and after an
extension, consistent final state/history, AR/MTP D1/D2 ids and a single
emission of the first token. They use synthetic data only and stay ignored by
default.

```sh
rtk proxy env CARGO_NET_OFFLINE=true \
  SARAGOSSA_RUST_MTP_HISTORY=committed SARAGOSSA_RUST_PREFIX_CACHE=1 \
  SARAGOSSA_RUST_DECODE_RESIDENT_FULL=1 SARAGOSSA_RUST_KV_BF16=1 \
  SARAGOSSA_RUST_PREFILL_KV_SHARED=1 SARAGOSSA_RUST_MTP_PREFILL_RESIDENT=1 \
  SARAGOSSA_RUST_MTP_LOOKUP_DRAFT=0 SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH=0 \
  SARAGOSSA_RUST_MTP_EARLY_FIRST_TOKEN=1 \
  SARAGOSSA_RUST_MTP_APPEND_KV_ORACLE=0 \
  cargo test --all-features --lib -- --ignored --exact --nocapture \
  decoder::tests::mtp_bf16_busy_claim_memory_guard_cleans_setup \
  decoder::tests::mtp_bf16_post_seed_refusal_rebuilds_f32_and_streams_once
```

## Local model, greedy ids and memory

Provide the two local paths through `MODEL_DIR` and `MTP_SIDECAR`. Nothing
is downloaded. Build before measuring, to keep the compiler out of the memory
peak. The test prints the ids and the bytes reserved by the history, then
requires AR = MTP cold and warm. By default, it repeats a technical text up
to the exact token count; `SARAGOSSA_MTP_VALIDATION_PROMPT` lets you supply a
local text file.

```sh
rtk proxy taskpolicy -b env CARGO_NET_OFFLINE=true cargo test --release --all-features --lib --no-run
for tokens in 4096 32768 262144; do
  for depth in 1 2; do
    rtk proxy /usr/bin/time -l taskpolicy -b env CARGO_NET_OFFLINE=true \
      SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL="$MODEL_DIR" \
      SARAGOSSA_RUST_MTP_SIDECAR="$MTP_SIDECAR" \
      SARAGOSSA_REQUIRE_REAL_MODELS=1 \
      SARAGOSSA_RUST_MTP_HISTORY=committed SARAGOSSA_RUST_PREFIX_CACHE=1 \
      SARAGOSSA_RUST_DECODE_RESIDENT_FULL=1 \
      SARAGOSSA_RUST_DECODE_RESIDENT_FULL_LINEAR=1 SARAGOSSA_RUST_GPU_ARGMAX=1 \
      SARAGOSSA_RUST_PREFILL_KV_SHARED=1 SARAGOSSA_RUST_MTP_PREFILL_RESIDENT=1 \
      SARAGOSSA_RUST_KV_BF16=1 SARAGOSSA_RUST_MTP_LOOKUP_DRAFT=0 \
      SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH=0 \
      SARAGOSSA_RUST_MTP_APPEND_KV_ORACLE=0 \
      SARAGOSSA_MTP_VALIDATION_TOKENS="$tokens" \
      SARAGOSSA_MTP_VALIDATION_DEPTH="$depth" \
      cargo test --release --all-features --lib \
      decoder::tests::mtp_bf16_real_greedy_ids_and_memory \
      -- --ignored --exact --nocapture
  done
done
```

Run again with `SARAGOSSA_RUST_MTP_ADAPTIVE_DEPTH=1` for the adaptive mode
and, separately, `SARAGOSSA_RUST_MTP_APPEND_KV_ORACLE=1` for the append
oracle. Limit the size to the window the model actually supports.

The RSS peak from `time -l` covers the whole process (weights, trunk,
scratch, AR then MTP): it is not the size of the history alone. The reserved
bytes and the pointers are checked by the tests; the physical gain and the
timings must be measured on the target hardware. No GPU numerical identity or
RSS saving is inferred from the CPU tests alone.
