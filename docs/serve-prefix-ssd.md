# Persistent prefix cache of `serve`

Persistence is off by default. To choose the storage location explicitly, run

```sh
saragossa serve --model chat="$MODEL" \
  --prefix-cache-ssd-dir "$CACHE" --prefix-cache-ssd-gib 32 \
  --prefix-cache-ssd-priority-tokens 4096
```

`CACHE` is a **dedicated, private** directory, created with mode 0700 if
absent. An existing directory accessible to the group or others is refused.
On Unix, the writer creates staging and entry directories with mode 0700
and files with mode 0600. The cache rejects symbolic links at any level
within an entry, even when the target is inside the same directory.
The equivalent variables are `SARAGOSSA_SERVE_PREFIX_SSD_DIR`,
`SARAGOSSA_SERVE_PREFIX_SSD_GIB` and
`SARAGOSSA_SERVE_PREFIX_SSD_PRIORITY_TOKENS`. CLI options take priority.
The budget is expressed in whole, strictly positive GiB; 32 by default.
An exclusive OS lock forbids two servers in the same directory and is
released when the process dies. Do not modify this directory while the
server is running.

Alternatively, set `prefix_ssd = true` under `[serve]` in the TOML profile
or pass `--set serve.prefix_ssd=true`. This opts in to the same 32 GiB
budget and a private `saragossa/prefix-ssd` directory under the absolute
`XDG_CACHE_HOME`, otherwise under `~/Library/Caches` on macOS or `~/.cache`
elsewhere. An explicit directory wins. Budget and priority settings alone
do not enable persistence. Changing the storage policy requires a restart.

**Upgrades on Unix require a restart.** With either a session or a shared
SSD cache, `SIGUSR2` logs a refusal before starting a child or draining
connections. The current server keeps accepting requests. Even in
`sequential` mode the child would need `cache.lock` before it could signal
readiness. Stop the server, wait for it to exit, then start the new binary.

## Sharing system and tool prefixes

For several sessions belonging to **one tenant**, give the server a stable
namespace. For example, start two engines with

```sh
saragossa serve --model chat="$MODEL" --engines 2 \
  --set serve.prefix_ssd=true --prefix-cache-ssd-share project-a
```

The name is 1–128 ASCII letters, digits, dots, underscores or hyphens.
Sharing requires an explicit SSD opt-in. The server binds the namespace to
its single accepted bearer for TCP, or to the private socket path for Unix.
Unix sockets keep their path-based scope even when an API key is configured.
Changing the TCP bearer or namespace gives a cold cache. Sessions cannot choose
the namespace or boundary. The operator must use separate servers and
credentials or private sockets for untrusted tenants. A proxy that maps
multiple tenants to one bearer cannot provide this isolation. Anyone in
one trust domain can test for a known prefix through timing or reuse counts.
Only put common instructions and declarations in this part of the prompt.

**Shared mode persists only the approved prefix.** It renders the initial
system messages and active tool declarations in isolation, without a
generation marker, and verifies the entire token sequence against the
actual input. It rounds down to complete blocks (256 tokens by default)
and respects resident alignment and minimum suffix length. A tokenization
mismatch, incompatible block geometry or missing preamble disables sharing
for that request. User and assistant turns, tool results and later system
messages are excluded. The normal content, model and mode checks still
apply. No client-supplied token count or marker is trusted.

Qwen ChatML, Gemma 4 and Flint have independent preamble renderers. Other
templates skip persistence in shared mode. The model's length ceiling always
applies to the full prompt. Before a split, the K/V guard counts all rows
outside the usable RAM prefix, including the private suffix. For example,
65,536 resident tokens followed by 300 new ones require 300 rows if the
prefix stays in place. A cold request requires all 65,836 rows. Metal
checks the extension again while holding the buffer claims. An in-place
bf16 extension shares the new rows. In f32, the guard counts both the
new rows in the reserve and their CPU readback, 8 bytes per K or V value.
If the reserve is exhausted or busy, a new full-attention buffer needs all
65,836 rows at the destination precision while the original is still live. The check
excludes unused growth reserve, scratch and mirrors. An SSD read also needs
memory to rebuild its state. AR keeps session-local RAM blocks and can
extend a shorter block to publish the approved boundary before processing
private rows. A single engine retains the decoder's longest compatible RAM
prefix, including private turns. Only the approved boundary can reach disk.
The decoder RAM cache operates within one trust domain across sessions,
as it does in ordinary mode.

MTP and DFlash skip sharing when resident extension is unavailable, including
Gemma 4 and `SARAGOSSA_RUST_PREFILL_RESIDENT=0`. Shared committed MTP seeds
use f32 so requests with different private lengths can reuse one entry.
The suffix uses the request's own history precision. DFlash checks RAM for
the boundary and its captures before reading the SSD. Batches do not install
a per-request prefix.
Ordinary SSD mode without `--prefix-cache-ssd-share` retains session-based
persistence of full prompts and blocks.

All engines use one index, one writer and one disk budget. Each successful
read builds independent state. A busy index falls back to prefill. The
writer and reader use a separate SSD memory guard with one engine. Earlier
single-engine builds checked the disk budget on read without reserving RAM.
Reads now reserve **1× the serialized size** until reconstruction finishes.
Under memory pressure this can defer a read that previously went ahead.
The reservation is released before returning the state. With multiple
engines, both use the engines' common guard and reads reserve twice the
serialized size to cover overlapping copies. Readers pin their entries
without holding the index lock during reconstruction. A refused
reservation leaves the entry available for a later request. Multiple
engines still disable the decoder's internal RAM cache, TTS prefill memo
and batching. The exclusive lock still prohibits a second server process.

The budget applies to the sum of the logical sizes of published and
in-publication files, excluding filesystem metadata. It is global to the
server, all models and sessions combined. The LRU evicts ordinary entries
first, then priority entries. Prefixes of at most 4096 tokens are priority:
serving a system prompt alone keeps this boundary. Zero disables this
priority. It does not depend on any priority value received from the
network. A new ordinary entry does not evict a priority entry to make room
for itself.

## Resume paths

The AR cache of `serve` first looks for its best boundary in RAM, then a
longer boundary on SSD. Only the lengths present in the persistent index are
probed. The retained boundary returns to RAM and the suffix follows the
existing extension path. Newly prefilled or extended states are offered for
writing immediately: their RAM eviction or a restart therefore does not
force a new prefill after publication. The block size, the extension
break-even threshold and the memory guards stay those of the existing cache.

In ordinary mode MTP and DFlash reuse the decoder's snapshot points for trunk KV,
GatedDeltaNet/conv states, last hidden row, committed MTP history if it
exists, and DFlash captures. Both look up the exact prompt. Committed MTP
can also extend a shorter aligned disk entry when its RAM cache is enabled.
The AR, MTP
fresh/committed and DFlash modes have distinct keys. Warmup prompts and
diagnostic ablations are not persisted.

In ordinary mode sessions are isolated by SHA-256, with no path supplied by a request. The
absence of a session keeps a shared space. This isolation applies to the
disk tier; it does not change the historical policy of the MTP RAM cache.

## Integrity and publication

Post-prefill format version 5 keeps the existing precisions and adds the
signed RoPE delta and the positional context of the internal vision
oracles. Format v4 is refused; media transports stay closed. The key
includes the exact tokens, the KV format, the numeric settings, the binary,
the configuration and the model sources. The sources include **all bytes of
the shards**, the sidecars, the tokenizer and its configuration: the
existing full hashing is stricter than weight sampling. It is done at load
time and excluded from the reload/prefill measurements. The sources'
metadata is re-checked before writing and restoring. Changing build or
numeric settings creates another identity; old entries incompatible with the
build/format are deleted at startup. The fingerprint excludes
`SARAGOSSA_SERVE_PREFIX_SSD_*` and their `RETI_` aliases: changing the
directory, the budget, the priority or the staging does not modify the
state. It also excludes this closed list of suffixes, for both the
`SARAGOSSA_` and `RETI_` prefixes:

- `SERVE_LOG_PROMPT_FINGERPRINT`, `SERVE_LRU`, `SERVE_MODEL_POOL`;
- `SERVE_MAX_CONNECTIONS`, `SERVE_QUEUE`, `SERVE_MAX_INFLIGHT_BYTES`;
- `SERVE_OOM_GUARD`, `SERVE_MEMORY_CAP_BYTES`, `SERVE_MEMORY_HEADROOM_BYTES`;
- `SERVE_PREFIX_CACHE_BYTES`, `SERVE_PREFIX_CACHE_BLOCKS`,
  `SERVE_PREFIX_BLOCKS_PER_SESSION`.

These variables tune transport, diagnostics or cache admission. To be safe,
any other engine flag stays in the key, notably unknown variables, batching
and `SERVE_PREFIX_BLOCK_TOKENS`.

Each blob and the manifest carry a SHA-256. Before any blob allocation, the
reader validates the full key, the per-layer dimensions, the lengths, the
dtypes and the model's geometric budget. The manifest is limited to 16 MiB;
the total size of the entry is limited to the SSD budget. Symbolic links
and arbitrary blob paths are refused. An invalid entry (format,
dimensions, identity, checksum) is deleted and the ordinary prefill resumes.
A read I/O error, including a momentarily inaccessible file, instead keeps
the entry and its accounting for a new attempt. Metal resource errors are
also kept: they do not prove that the bytes are corrupted. This policy
avoids destroying a healthy cache during an unavailability; no partially
read state is exposed. Startup cleanup stays conservative and may remove
entries that cannot be validated on open. The files are not encrypted: they
contain states derived from the prompts, to be kept in a private location
chosen by the operator.

A single snapshot is admitted between the start of its preparation and its
publication. Before any copy or blit, the engine estimates the blobs (KV,
recurrence, MTP history and captures) and their temporary memory. It
refuses an estimate that exceeds the SSD budget, the current free space or
the RAM staging cap. By default, the latter is **a quarter of physical
RAM**, or a quarter of `SARAGOSSA_SERVE_MEMORY_CAP_BYTES` if that explicit
budget is lower. If only one of these values is known, it serves as the
base; if neither is known, the fallback is 512 MiB. On a 128 GiB machine
with no explicit budget, the cap is therefore **32 GiB**: it admits
snapshots of about 5.3 GB at 32k tokens and 21.2 GB at 128k, with their
temporaries. A single staging can occupy this quarter; the rest stays
available for the other engine states.
`SARAGOSSA_SERVE_PREFIX_SSD_STAGING_MIB` replaces this computation (whole,
strictly positive MiB), for example
`SARAGOSSA_SERVE_PREFIX_SSD_STAGING_MIB=32768` sets 32 GiB. This RAM cap
includes a conservative 128 MiB margin for manifests and metadata, as well
as the temporary Metal copies; the disk upper bound reserves 16 MiB for the
manifest. A `MemoryGuard` reservation with the limits of `serve` is held
until the worker finishes. The staging cap therefore does not guarantee
admission if the process footprint leaves too little available memory, even
with a high explicit setting. **The admitted copy stays synchronous**. The
free-space check is preventive: an external concurrent write can still make
publication fail. The worker computes the checksums and performs all blob
writes, syncs and renames. It publishes a complete `pending` directory by
`rename`, after `fsync` of the files and directories. A hard stop before
publication leaves a temporary that is deleted at restart.

Refusals are remembered before any new copy: at most 1024 hashed names and
reasons, for 60 seconds, without renewing the delay on a hit. This covers
the caps, the priority and worker errors. After a publication error, the
writer stays stopped until restart: no RAM hit then prepares a new
snapshot.

A busy queue makes the new candidate give up, without waiting. During
publication, an unavailable disk lookup falls back to prefill; the engine is
never made to wait for the writer. Persistence is therefore best effort
under load. Wait for `prefix_ssd written` before stopping the server to
verify a cold resume. A disk error is logged and does not make a generation
fail. The full cache is neither compressed nor mapped without copy on read;
Metal buffers are rebuilt by the existing snapshot reader.

## Verification and measurement

### Shared prefixes

The CPU oracles exercise authorization, block rounding, publication and eviction,
isolation across threads and restarts, greedy output, MTP history, DFlash
captures and memory admission. The ignored Metal oracles compare 24 greedy
ids in the decoder and 24 tokens of decoded text through the server's
`complete` path. Both use a cold reference, two sessions and a restart,
with 1,024 shared tokens and the decoder RAM cache disabled. A third Metal
test enables that cache and checks admission with competing RAM entries,
the resident row and per-op thresholds, and a prefix that outgrows its reserve.

```sh
python3 -I -B tools/gpulock.py run --owner ssd-prefix --prio 25 -- \
  nice -n 10 env CARGO_BUILD_JOBS=2 cargo test --features metal,devtools \
  --lib --bin saragossa shared_ssd_metal -- --ignored --test-threads=1
python3 -I -B tools/gpulock.py run --owner ssd-prefix --prio 25 -- \
  nice -n 10 env CARGO_BUILD_JOBS=2 cargo build --release --bin saragossa
python3 -I -B tools/gpulock.py run --owner ssd-prefix --prio 25 -- \
  nice -n 10 python3 -I -B tools/bench_serve_shared_ssd.py \
  --model "$MODEL" --engines 2 --output "$OUT"
```

Use a local Qwen chat model supporting at least 66k context and a new output
directory. The harness forces AR, preloads the server, sends the same greedy
request in sessions A then B and repeats B after restart. Each length uses
an empty private cache. TTFT runs from the HTTP request to the first nonempty
SSE text delta. The role event does not count. The script checks one snapshot,
zero cold reuse, then two confirmed disk hits of exactly 16,384 or 65,536
tokens, equal generated lengths and identical text hashes. The private tail
exceeds one block. The performance target is at least 50% lower TTFT on
both hits at both sizes. This is a target, not a measured result. The JSON
reports and logs remain under `$OUT`. Temporary snapshots are removed.

### Ordinary session cache

The synthetic tests cover KV and recurrent bits, greedy tokens, resuming in
separate processes, checksums, versions, dtypes, incompatible models,
hostile sizes, interruptions, LRU/priorities, concurrency and admission
limits. The existing format tests also cover MTP history and DFlash
captures. The AR resume test checks the A/B isolation via
`load_persistent_prefix`, then the return to A. The ignored oracle
`synthetic_metal_bf16_greedy_survives_restart` requires no external
weights: it compares greedy ids on Metal after reopening the store and
rebuilding the model, with shared bf16 KV and GPU recurrence.

```sh
python3 -I -B tools/gpulock.py run --owner prefix-ssd-test --prio 10 -- \
  cargo test --all-features synthetic_metal_bf16_greedy_survives_restart \
  -- --ignored --nocapture
```

```sh
cargo test --all-features decoder::state_snapshot
cargo test --all-features serve::args
cargo build --release --example prefix_ssd
```

Measurement at **32768 and 131072 exact tokens** on the chosen local model,
under the repo's GPU lock (no download). Set `MODEL` to the local
Qwen3.8-27B-u4ls directory. The default staging on 128 GiB covers these
sizes; on a smaller machine or with a reduced memory budget, adjust
`SARAGOSSA_SERVE_PREFIX_SSD_STAGING_MIB` as needed for the available
memory. Check `prefix_ssd written` before interpreting a resume. The memory
guard still applies even with a raised cap. The output directory must be
new:

```sh
python3 -I -B tools/gpulock.py run --owner prefix-ssd --prio 10 -- \
  python3 -I -B tools/bench_prefix_ssd.py \
  --model "$MODEL" --mode ar --output /tmp/prefix-ssd-ar

python3 -I -B tools/gpulock.py run --owner prefix-ssd --prio 10 -- \
  python3 -I -B tools/bench_prefix_ssd.py \
  --model "$MODEL" --mode mtp --output /tmp/prefix-ssd-mtp
```

The script starts three processes per length: no SSD, empty SSD, then
re-read after restart. It requires exact equality of the 32 ids produced
and reuse in the warm phase. It keeps the JSON files and logs, and prints
prefill, prefill with staging, reload and ratio. If the binary fails, the
script also prints its log (stdout and stderr) on stderr, with the length,
the phase and the log path. The temporary SSD files are deleted afterwards.
The MTP oracle disables an implicit DFlash drafter to measure the MTP
history. The synthetic tests do not presume any gain on the real model.

The example measures the same prefill/resume APIs as `serve`, without HTTP
transport or chat template, with a repeated synthetic prompt. To measure
the transport as well, start the server with the options above, then:

```sh
saragossa bench-serve --model chat --requests 1 --concurrency 1 \
  --prompt-tokens 32768 --max-tokens 32 --timeout-secs 1800
```

Wait for publication, restart the server with the same options and repeat
the command; start over at 131072. The HTTP client uses an approximate
length: take `prompt_tokens` from the server log as the reference. Compare
`prefill_ms` and `prefix_ssd hit ... reload_ms`, not the weight loading. The
OS page cache can speed up re-reads: this protocol measures a server
resume, not a physically cold SSD. To test a machine after an OS restart,
keep an operator cache and the same settings/binary; do not purge system
caches during other work.
