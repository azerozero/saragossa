# Flash-Next oracles (`qwen4_exp`)

Python tools that produce the reference outputs for the CPU reference in
`src/qwen4_exp/`. They sit alongside the engine: the crate never runs them
and does not depend on them at runtime.

| File | Role |
|---|---|
| `make_mini_fixture.py` | N1 fixture `tests/fixtures/qwen4exp_mini`: small random model exactly representable in q4e8, official transformers outputs |
| `oracle_dump.py` | N2 goldens on the real q4e8 weights: official layers, routing, QSA scores, `provenance.json` |
| `oracle_common.py` | Reading the q4e8 weights, building the official layers, capturing the top-k |

## Development dependencies (outside the crate)

These versions are pinned: they produce the frozen goldens and shas.

| Package | Version |
|---|---|
| torch (CPU) | 2.14.1 |
| transformers (module `qwen4_exp`) | 5.20.2 |
| safetensors | 0.8.0 |
| numpy | 2.5.4 |
| tokenizers | installed as a dependency of transformers |

Install in a throwaway virtual environment, outside the repository. Always run
Python with `-I`:

```bash
python3 -m venv /tmp/venv-flashnext
/tmp/venv-flashnext/bin/pip install torch==2.14.1 transformers==5.20.2 safetensors==0.8.0 numpy==2.5.4
```

## Regenerating the N1 fixture

```bash
/tmp/venv-flashnext/bin/python -I tools/flashnext/make_mini_fixture.py tests/fixtures/qwen4exp_mini
```

Default seed: 20261110, overridable with `FIXTURE_SEED`. The script rejects a
seed for which a router has a margin below 1e-4 at the top-k threshold. It also
searches for a QSA input with a clear margin, above 1e-3, for the
`qsa_clear.*` golden.

After regenerating, update the frozen sha256 values in
`src/qwen4_exp/tests.rs`.

## Producing the N2 goldens

```bash
Q=ai_model/Qwen3.8-Flash-Next-MLX-q4e8
/tmp/venv-flashnext/bin/python -I tools/flashnext/oracle_dump.py --layers $Q $Q/tokenizer.json docs/perf/mtp-pairwise.md <output>
/tmp/venv-flashnext/bin/python -I tools/flashnext/oracle_dump.py --full   $Q $Q/tokenizer.json <output>
SARAGOSSA_QWEN4EXP_DIR=$Q SARAGOSSA_QWEN4EXP_GOLDEN=<output> \
  cargo test --release --lib qwen4_exp::tests::n2 -- --ignored --nocapture
```

Cost: about 2 min for `--layers` (8000 tokens, 4 layers) and 18 min for
`--full`. The peak is about 17 GB, including the f32 experts of one layer, which
take 10 GB.

Each golden has its own entry in `provenance.json`. The tests check it
before inference:
- the fingerprint of the golden;
- the fingerprints of `config.json` and of each opened weight file,
  recomputed on disk, including `ngram/meta.json` and the table it points to;
- the transformers version and the `sdpa` backend.

A given directory rejects goldens from different origins. Compatibility is
checked before the computation, then again before an atomic publication: on
refusal, the existing files stay intact. Check with:
`python -I tools/flashnext/oracle_dump.py --selftest`.
