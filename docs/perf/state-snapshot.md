# Post-prefill disk snapshot

Opt-in development tool to repeat the decode of a long prompt without
recomputing its prefill. No download and no weight change.

```sh
export SARAGOSSA_RUST_STATE_SNAPSHOT=/tmp/saragossa-state
# Then run the usual run/serve command, with the same ids and flags.
```

The first pass creates an `entry-*` per prompt fingerprint and mode, with
`manifest.json` and a `state-*` directory of raw blobs. The next one logs
`state_snapshot hit ... (prefill skipped)` and restores the state before
seeding the resident decode. The flag is frozen at first access (OnceLock):
set it before loading, then restart the process to change it. Without the
flag at startup, the snapshot path reads no weight; only the environment
fingerprint is captured. An API built from tensors without weight paths
refuses this diagnostic mode.

The key includes the SHA-256 of the ids (u64 little-endian), the source
paths, sizes, mtimes and, on Unix, the inode/device and ctimes of the
loaded shards, of the index and of the configuration if they exist, as well
as the MTP sidecars and the DFlash drafter. Each file also carries a
fingerprint of its **entire content**: SHA-256 of 4 MiB blocks, then
SHA-256 of their ordered combination with the size and the split. This
fingerprint does not depend on the thread count. An in-place modification
that keeps size, mtime and inode is therefore detected at the next load;
the limit of the old metadata-based identity is lifted.

Hashing is computed just before the weights are read, only if snapshot mode
is active, with no disk cache of fingerprints. Metadata is checked
before/after hashing (path and open descriptors), after loading, at
re-read, and before any write/publication. The Unix ctime also lets us
reject a concurrent write that restores the mtime. A change refuses the
snapshot with a diagnostic, keeps the normal prefill and forbids writing
it. Sources must stay immutable while in use; on platforms without a Unix
ctime, the race guard stays limited to observable metadata changes. The
current format is identified by `FORMAT_VERSION`: old manifests are refused,
then replaced after a full prefill.

Diagnostics that remove computations disable all snapshot reads and
writes, with the flag name in the diagnostic:

- `SARAGOSSA_RUST_MOE_COOP_SKIP_GEMM` and `SARAGOSSA_RUST_MOE_COOP_SKIP_SHARED`
  use `env_flag`. Only `1`, `true` and `on` activate a skip and trigger snapshot
  refusal. Values are trimmed and matched case-insensitively. An unset flag,
  `0`, `false`, `off`, an empty value or an invalid value leaves the skip off.
- `SARAGOSSA_RUST_VERIFY_SKIP` is refused by presence, even outside the
  scope of the bench where it actually alters the computations;
- `SARAGOSSA_RUST_KV_BF16_SIM_KONLY` and `SARAGOSSA_RUST_KV_BF16_SIM_VONLY`
  are refused as soon as a true value is observed: they alter the KV seed.

The historical `RETI_*` aliases follow the same rules. The checks are
repeated on demand, at read and at write: enabling an MoE flag late does
not allow reusing or publishing a snapshot. The KV simulations are watched
from the moment the flag is read, even through a OnceLock accessor. The
first diagnostic observed active makes this refusal permanent for the
process, even after the flag is removed and for states coming from the
in-memory prefix cache.

CLI and server warmup prompts (AR and MTP) neither read nor write a
snapshot. A missing entry on the first run logs
`state_snapshot absent mode=… tokens=…`; invalid entries stay refused.

The key also includes the AR/MTP/DFlash mode, the configuration, the KV
dtype and a fingerprint of all `SARAGOSSA_*` and `RETI_*` variables,
sorted and captured once at the first access to a runtime flag, keeping
non-Unicode names and values losslessly. The Metal executor profile, the
full pairwise case and the resident linear-attn forcing outside the
environment are added on each request. The endianness and the SHA-256 of the
current binary complete the key; the latter is memoized per process and
also covers default values. Each blob also carries its SHA-256 and size.
Before any blob allocation, the full geometry (KV, CPU and Metal conv/SSM,
last row, MTP history and DFlash captures) is checked against the model and
the token count, with checked arithmetic and a cumulative budget. Each KV
segment contains whole rows. Reads have a fixed length: a file that grows
cannot increase the allocation. Another build is explicitly refused. An
incompatible key, an incomplete manifest or a corrupted blob triggers a
normal prefill with a diagnostic. Any write error logs
`state_snapshot refused: …; normal prefill, no write` and lets generation continue.

The KVs keep their f32/bf16 bits, their segments and their absolute base
for sliding windows. Only live rows are written, never the decode reserve.
The CPU and Metal conv/SSM states, their geometry and the SSM dtype are
kept. Metal restoration reuses that of the prefix cache. The last
normalized row serves the first token; MTP keeps its already-seeded
history, DFlash its layer captures and, if needed, the history for the
switch to MTP. No seeding then depends on a vanished prompt hidden state. A
generation interrupted before the MTP seeding is complete does not publish
an incomplete snapshot.

Blobs are written to temporary files, synced, then renamed; the manifest
is published atomically last. Each entry keeps a single active manifest;
the DFlash to MTP switch thus keeps the initial prompt. Old generations
stay on disk so as not to invalidate a concurrent reader; delete the
directory while nothing is running to purge them, or use one directory per
experiment. No weight or local path is added to the repo. Snapshots
contain states derived from the prompt and stay local artifacts.

## Limits and cost

A symbolic link swapped A→B→A during loading is not detected: this local
development tool must not point to paths modified while it runs.

Do not use this mode to measure prefill, TTFT or the memory peak. The
"prefill" time includes I/O and checksums; re-reading allocates CPU and
GPU buffers different from a normal prefill. Weights are still loaded
normally. The cache is not a generation checkpoint: it keeps no sampler in
progress, no already-decoded tokens and no speculative arena in progress.
Changing an engine variable at startup deliberately invalidates the key,
even if that setting only affects decode. The fingerprint keeps the
environment of the first runtime access: set all settings before this first
access and restart to change them. Late diagnostics are still watched. No
identity result with weights is presumed.

Hashing adds a full read of the sources on every load, including on a hit.
It uses `std::thread::scope`, at most eight threads (depending on available
parallelism), a 4 MiB buffer per thread and 32 bytes per block for the
combination: no full copy of the weights in RAM. The CPU/I/O cost depends
on the storage and the system cache. Each hashed file produces
`state_snapshot hash_ms=… bytes=…`; add these lines up to measure the cost
on a 16 GB model, sidecars included. No cost on a real model was measured
here. Later checks within the same load compare metadata, without re-reading
all the weights for each prompt.

The KV costs `2 × tokens × sum(kv_heads × head_dim) × bytes_per_value`.
For Qwen3.8-27B at 262,144 tokens, 16 full-attention layers, 4 KV heads
and head_dim 256: **16 GiB in bf16**, **32 GiB in f32**, excluding linear
states (~144 MiB of f32 SSM for 48 layers, plus conv). The f32 MTP history
adds about 2 GiB if its layer uses the same dimensions. DFlash captures add
`kept rows × captured layers × hidden_size × 4` bytes. The other entries
and old generations add to these figures. Measure the real total with
`du -sh "$SARAGOSSA_RUST_STATE_SNAPSHOT"`.

## Verification

Without weights: f32/bf16 round trip and CPU recurrent states,
captures/history, rejection of another build, corruption and interrupted
publication. The regressions also cover replacement and in-place
modification with identical size/mtime (shards, index, config, sidecars and
drafter), deterministic hashing with several thread counts, metadata
races and refusal of active ablations under both canonical and legacy names.
MoE flag tests cover snapshot eligibility when the flags are unset, empty,
`0` or `false`. Other regressions cover refusal to write after a modification,
the short-circuit without flag, frozen settings, oversized sparse blobs,
fallback after misaligned KV segments, and generation in a non-writable
snapshot directory.

```sh
cargo test --lib decoder::state_snapshot
```

The following two identity tests are **ignored**, to be run manually under
the usual GPU lock. They load only the indicated local model (a small model
with an MTP head can replace the 27B), with no download. Each mode compares
24 greedy ids between a full run, a write and a re-read, with a fresh
process for each phase and an assertion of the disk hit.

```sh
SARAGOSSA_TEST_MODEL=/path/to/model \
SARAGOSSA_RUST_MTP_HISTORY=committed \
SARAGOSSA_RUST_MTP_FRESH_CACHE=0 \
cargo test --lib --features metal \
  decoder::state_snapshot::tests::identity_weights \
  -- --ignored --nocapture --test-threads=1
```

The filter runs AR and MTP. The test fails if the MTP head is missing.
DFlash is serialized and restored, but is not covered by this oracle with
weights.
