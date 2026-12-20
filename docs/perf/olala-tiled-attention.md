# Olala tiled prefill precision

The [Xp bf16 default](olala-v4.md) includes precise tiled attention. Set `SARAGOSSA_OLALA_FAST_ATTENTION_TILED`
to `precise` for split softmax weights or `fast` for the original NAX product.
The boolean shorthand `1` and the `attention_tiled` entry in
`SARAGOSSA_OLALA_FAST` select `TiledPrecision::DEFAULT`, which is `Precise`:
on the reference M5, V.2 at 4096 rows costs 50 ms against 42 ms for `fast`, and
the KL smoke mean drops from 1.0e-2 to at most 3.8e-4. An explicit variant overrides the list entry.
`SARAGOSSA_OLALA_EXACT=1` disables both. Single rows still follow the
independent online attention switch. A wrapped KV span, d16 or unavailable
NAX uses the same f32 Steel kernel for both variants.

## Where precision is lost

The original d128 smoke at `97732ba7` used 42 NAX dispatches and zero Steel
dispatches. Mean KL against exact was 0.01016, 0.002701 and 0.005431.
The d16 synthetic session exercises Steel. The original d128 kernel test
allowed an absolute error of 1/256 plus 3e-5 for unit-bounded values.

Olala rounds Q, K and V to bf16 before **all** three paths. Loading Q as
bf16 again is lossless. The tiled dot accumulates in f32. It applies the
softcap in natural units before masking, then uses base-2 exponentials
with f32 maxima, rescaling, row sums and output accumulators.
The leading suspect is the relaxed mixed f32 × bf16 matrix product.
It can narrow the unnormalized exponentials P before multiplying by V,
while the denominator still sums the original P. A small context error
can cross a bf16 boundary on either branch before differential subtraction.
Nearly equal branches amplify the relative error. Near-tied experts can
then change routes. The smoke alone cannot attribute a route flip to a
specific rounding step.

The precise specialization computes `hi = bf16(P)` and
`lo = bf16(P - f32(hi))` once per tile after the row sum. Each V fragment
feeds two products into the same f32 accumulator. The dot, softcap, masks,
online rescaling, denominator and branch rounding stay unchanged.
For normal values with round-to-nearest, the relative bound on P goes
from 2⁻⁸ to 2⁻¹⁶. This bound does not apply to a difference or to KL.

## CPU probe

`tiled_attention_precision_stages_cpu` compares 16 pairs of correlated
d128 queries over 512 keys with sequential f32 attention. It uses a fixed
seed, the same bf16 inputs, scale 1/128, cap 150 and a noise coefficient
of 0.98 to stress cancellation. Each tiled arm uses the same 16-wide
partial dots and 32-key online softmax. The CPU approximates the reduction
order and exponentials. Model KL requires the real smoke below.

| P used for the value product | Context relative L2 | Signal values rounding differently | Differential relative L2 |
|---|---:|---:|---:|
| f32 control | 6.03e-7 | 1/2048 | 9.42e-4 |
| Single bf16 | 1.36e-3 | 778/2048 | 9.09e-2 |
| Split bf16 | 2.10e-6 | 2/2048 | 9.43e-4 |

## GPU checks

Use the bf16 checkpoint, the llama.cpp greedy fixture and the v3 development
corpus. Export `SARAGOSSA_OLALA_DIR`, `SARAGOSSA_OLALA_GREEDY` and
`SARAGOSSA_OLALA_CORPUS` to their local paths. Run each arm in a fresh
process because the runtime flags are cached.

```sh
session=decode_resident::olala::session_tests
combo=weights,reorg,linear,attention,geodesic,router,experts
olala_tiled_test() {
  local variant=$1 nax=$2 levers=$3
  shift 3
  rtk proxy python3 -I -B tools/gpulock.py run --owner s6attn9 --prio 25 -- \
    nice -n 10 env CARGO_BUILD_JOBS=2 SARAGOSSA_OLALA_QUANT=0 \
    SARAGOSSA_OLALA_EXACT=0 SARAGOSSA_OLALA_PREFILL_CHUNK=256 \
    SARAGOSSA_RUST_PREFILL_ATTN_NAX="$nax" SARAGOSSA_OLALA_FAST="$levers" \
    SARAGOSSA_OLALA_FAST_ATTENTION_TILED="$variant" \
    cargo test --release --all-features --lib -- --ignored --exact \
    --nocapture --test-threads=1 "$@"
}
olala_tiled_test precise 1 '' \
  metal_backend::tests::attention_online::tiled_attention_ring_window_and_softcap_synthetic \
  "${session}::olala_session_attention_tiled_matches_exact_synthetic"
olala_tiled_test 0 1 '' "${session}::olala_session_bits_digest_real"
smoke="${session}::olala_session_attention_tiled_kl_smoke_real"
olala_tiled_test fast 1 '' "$smoke"
olala_tiled_test precise 1 '' "$smoke"
olala_tiled_test fast 0 '' "$smoke"  # f32 Steel control
for variant in fast precise precise fast; do
  olala_tiled_test "$variant" 1 "$combo" \
    "${session}::olala_session_configured_profile_real" \
    "${session}::olala_session_decode_throughput_real"
done
```

The synthetic NAX probe uses one-term dots and an identity V. The first
key has weight 1 before normalization, so the first output gives the
reciprocal sum and dividing by it recovers each effective P. Compare the
printed gaps against f32, bf16 and split P. The real smoke isolates tiled
prefill against exact over three 512-token prefixes and eight forced tokens
each. The precise run requires mean KL ≤ 1e-3 **per scenario**. Check max KL
and route flips separately. See the [v4 decision](olala-v4.md) for the full results.

For the cost decision, compare median V.2 prefill time at 4096 with 112 NAX
dispatches in each arm. The original 42.482 ms gives a provisional ceiling
of 84.964 ms. Use the paired fast measurement for the actual 2× limit.
The split raises the matrix instruction count from 8 dot and 8 value products
per SIMD group per tile to 8 and 16. It adds no dispatch or KV reads.
The 1.5× instruction count does not establish wall time. Switch
`TiledPrecision::DEFAULT` to `Precise` when the smoke passes and the timing
ratio is at most 2. Keep the explicit controls for comparison.
