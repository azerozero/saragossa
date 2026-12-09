"""Competitor bench analysis: admissibility, per-request metrics, T1/T2/T3.

  VENV_PY -I bench/competitors/analyze.py RUN_DIR [REFERENCE]

The checkpoint's HF tokenizer (`tokenizers`, MLX venv) counts the tokens of
each event; without it, no throughput is exact.

Rules (protocol v5, post-night-1 decisions):
- Per-event counting: retokenization of the cumulative prefixes of the raw
  fragments; nᵢ = |tok(prefix i)| − |tok(prefix i−1)|. Throughput is **exact**
  if and only if the engine's EOS convention is set (`usage_counts_eos` in
  matrix.json), each nᵢ is at least 1 (no fragment merged into the previous
  one) and Σ nᵢ = |tok(whole text)| = N_text = N_usage − [EOS counted and
  "stop" finish], with no tolerance. An event of several tokens (speculative
  burst, UTF-8 character split over two tokens) is then counted exactly:
  k = n₁, and its tokens share its timestamp. Otherwise throughput is marked
  "≈" and the request is excluded from the latency at L tokens.
- Admissibility: status `ok` and all required proofs true; a false proof
  gives `validation_failed`, a missing proof `unverified`. Only `admissible`
  rows enter the tables and the freeze.
- Statistical unit: the prompt. Observations are paired by key (block, seed,
  repeat), hence by nonce; 95% CI by hierarchical bootstrap: blocks (loads),
  then prompts, then the block's keys. In a nested plan, each prompt belongs
  to a single block: prompts are drawn within each drawn block. The plan
  (the phase's `prompt_sets`) selects the draw; the historical crossed draw
  is unchanged. A prompt present in several blocks of a nested plan is an
  explicit error.
- `ttft_only`: short AR repeats of the 4k documents, mixed with the normal
  requests, with their own nonces. They feed the TTFT only; no throughput,
  latency at L, greedy identity or freeze. The input, no-cache and non-empty
  output proofs are still required; the output budget is the probe's own,
  never the 400 tokens of normal requests.
"""

import json
import math
import pathlib
import random
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from prompts import CHECKPOINT, is_4k  # noqa: E402
from results import read_results  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
BOOTSTRAP = 5000
BOOTSTRAP_SEED = 20261104
PRACTICAL = 0.05
# A second TTFT of an identical request under 80% of the first signals a cache.
CACHE_PROBE_RATIO = 0.8
SPEC_PAIRS = {
    "sar-mtp": "sar-ar", "sar-dflash": "sar-ar",
    "llq40-mtp": "llq40-ar", "llq40-dflash": "llq40-ar",
    "llkm-mtp": "llkm-ar", "llkm-dflash": "llkm-ar",
    "llmd-native": "llmd-ar", "llmd-native-s": "llmd-ar-s",
}
# Text comparisons across engines, informative only (different formats).
CROSS_PAIRS = {"mlx-ar": "sar-ar", "llq40-ar": "sar-ar", "llkm-ar": "sar-ar", "llmd-ar": "sar-ar"}
REQUIRED = ("usage", "output", "prompt_tokens", "ids", "no_reuse")


def tokenizer():
    try:
        import tokenizers
    except ImportError:
        return None
    return tokenizers.Tokenizer.from_file(str(CHECKPOINT / "tokenizer.json"))


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


def count_tokens(tok, text):
    return len(tok.encode(text, add_special_tokens=False).ids)


def derive(line, tok, eos_counted):
    """Metrics of an `ok` request; `exact` says whether per-event counting is proven."""
    out_events = [e for e in line["events"]
                  if e.get("content_chars", 0) + e.get("reasoning_chars", 0) > 0]
    usage = line.get("usage") or {}
    n_usage = usage.get("completion_tokens")
    m = {"n_usage": n_usage, "events_out": len(out_events), "exact": False,
         "finish_reason": line.get("finish_reason")}
    if not out_events:
        return m
    t_first, t_last = out_events[0]["t_ns"], out_events[-1]["t_ns"]
    m["ttft_s"] = t_first / 1e9
    if line.get("ttft_only"):
        # Exact event counting serves throughput and L, not the TTFT.
        # The output and short-budget proofs are checked separately.
        m.pop("exact")
        return m
    m["total_s"] = t_last / 1e9
    gaps = [(b["t_ns"] - a["t_ns"]) / 1e6 for a, b in zip(out_events, out_events[1:])]
    m["gap_p50_ms"] = percentile(gaps, 0.5)
    m["gap_p95_ms"] = percentile(gaps, 0.95)
    counts, n_retok = None, None
    if tok is not None:
        prefix, previous, counts = "", 0, []
        for event in out_events:
            prefix += event.get("text", "")
            current = count_tokens(tok, prefix)
            counts.append(current - previous)
            previous = current
        n_retok = previous
    m["n_retok"] = n_retok
    m["event_tokens_max"] = max(counts) if counts else None
    expected = None
    if eos_counted is not None and n_usage is not None:
        expected = n_usage - (1 if eos_counted and m["finish_reason"] == "stop" else 0)
    m["n_text_expected"] = expected
    # Exact if each event carries at least one whole token (nᵢ ≥ 1: no
    # fragment merged into the previous one) and the sum of the nᵢ equals the
    # engine's count exactly. An event of several tokens (speculative burst,
    # UTF-8 character split over two tokens and held back) stays exact: its
    # tokens share its arrival time.
    exact = (counts is not None and expected is not None and all(c >= 1 for c in counts)
             and sum(counts) == n_retok == expected)
    m["exact"] = exact
    if exact:
        k, n_text = counts[0], expected
        m["t_at_token_s"] = [e["t_ns"] / 1e9 for e, c in zip(out_events, counts)
                             for _ in range(c)]
    else:
        k = max(counts[0], 1) if counts else 1
        n_text = n_retok if n_retok is not None else (n_usage or 0)
    m["k"], m["n_text"] = k, n_text
    if len(out_events) > 1 and t_last > t_first and n_text > k:
        m["delivery_tok_s"] = (n_text - k) / ((t_last - t_first) / 1e9)
    # Memory: maxima sampled during prefill, then decode.
    samples = (line.get("memory") or {}).get("samples") or []
    prefill = [v for t, v in samples if t <= t_first]
    decode = [v for t, v in samples if t_first < t <= t_last]
    m["mem_prefill_max"] = max(prefill) if prefill else None
    m["mem_decode_max"] = max(decode) if decode else None
    m["mem_lifetime_max"] = ((line.get("memory") or {}).get("after") or {}).get(
        "lifetime_max_phys_footprint")
    return m


def proofs(line, expected, cache_probe):
    """Input proofs: True, False, or None if absent (\"unverified\")."""
    usage = line.get("usage") or {}
    ingest = line.get("ingest") or {}
    exp = expected.get(f"{line['prompt']}|{line['nonce']}")
    checks = {"usage": bool(usage.get("completion_tokens") is not None
                            and usage.get("prompt_tokens") is not None) or None}
    # Empty response (no token reported or no text received): failure, never
    # admissible. Night 2 counted an empty llmd-ar as a valid measurement.
    texts = any(e.get("content_chars", 0) + e.get("reasoning_chars", 0) > 0
                for e in line.get("events") or [])
    checks["output"] = bool(texts and (usage.get("completion_tokens") or 0) > 0)
    if line.get("ttft_only"):
        budget = line.get("max_tokens")
        sent = (line.get("body_params") or {}).get("max_tokens")
        # An 8-token probe need not produce 400 tokens. Checking its own
        # budget changes no proof of the normal requests.
        checks["ttft_budget"] = (is_4k(line["prompt"]) and type(budget) is int
                                  and budget > 0 and sent == budget
                                  and 0 < (usage.get("completion_tokens") or 0) <= budget)
    checks["prompt_tokens"] = (None if not exp or usage.get("prompt_tokens") is None
                               else usage["prompt_tokens"] == exp["prompt_tokens"])
    if not exp:
        checks["ids"] = None
    elif "prompt_fnv1a64" in ingest:
        checks["ids"] = ingest["prompt_fnv1a64"] == exp["fnv1a64"]
    elif ingest.get("kind") == "offline":
        # Computed outside the engine, already blocking in `expect`: true by
        # construction. The only proof measured engine-side is then `prompt_tokens`.
        key = "llmd_offline_fnv1a64" if line["engine"] == "llmd" else "transformers_fnv1a64"
        checks["ids"] = exp[key] == exp["fnv1a64"]
    else:
        checks["ids"] = None
    no_reuse = None
    engine = line["engine"]
    timings = line.get("timings") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if engine == "saragossa" and "reused_prefix_tokens" in ingest:
        no_reuse = ingest["reused_prefix_tokens"] == "0"
    elif engine == "llama" and "cache_n" in timings:
        no_reuse = timings["cache_n"] == 0
    elif engine == "mlx" and cached is not None:
        no_reuse = cached == 0
    elif engine == "llmd":
        # llmd has no counter: the "same document, different nonce" probe of
        # its load is the proof (None if absent). Fallback reserved to llmd;
        # elsewhere, a missing counter means unverified.
        no_reuse = cache_probe.get(load_key(line))
    checks["no_reuse"] = no_reuse
    return checks


# Nature of the `ids` proof per engine, written in the report (protocol section 5.4).
IDS_NATURE = {"saragossa": "read (request log)",
              "llama": "server-side reconstruction (/apply-template + /tokenize)",
              "mlx": "computed outside the engine (transformers); engine measurement = prompt_tokens only",
              "llmd": "computed outside the engine (NVFP4 tokenizer); engine measurement = prompt_tokens only"}


def load_key(line):
    return (line.get("entry_key"), line.get("run_seq"), line.get("attempt"))


def cache_probes(rows):
    """Validation diagnostic: consecutive identical requests of the same load.

    True if each second TTFT stays at or above 80% of the first, false otherwise;
    absent if the engine has no measured pair.
    """
    groups = {}
    for row in rows:
        if row["phase"] == "validate" and row.get("status") == "ok" and row.get("m", {}).get(
                "ttft_s"):
            key = (row["config"], row.get("attempt"), row["prompt"], row["nonce"])
            groups.setdefault(key, []).append(row)
    verdicts, ratios = {}, {}
    for (config, *_), group in groups.items():
        if len(group) < 2:
            continue
        engine = group[0]["engine"]
        ordered = sorted(group, key=lambda r: r["t0_wall"])
        ratio = ordered[1]["m"]["ttft_s"] / ordered[0]["m"]["ttft_s"]
        ratios.setdefault(engine, []).append(round(ratio, 3))
        verdicts[engine] = verdicts.get(engine, True) and ratio >= CACHE_PROBE_RATIO
    return verdicts, ratios


def strip_injected_prefix(line, prefix):
    """Remove a prefix the server adds to the content without the model generating it.

    llama-server (`--reasoning-format none`) copies the `<think>\\n\\n</think>\\n\\n`
    block already present in the prompt to the head of `content`: `usage` does not
    count it ("Paris" + EOS = 2 tokens). It is removed from the first event and
    from the text, and the row flags it (`injected_prefix_stripped`).
    """
    if not prefix or not line.get("content", "").startswith(prefix):
        return
    for event in line["events"]:
        if event.get("content_chars", 0) + event.get("reasoning_chars", 0) > 0:
            if not event.get("text", "").startswith(prefix):
                return
            event["text"] = event["text"][len(prefix):]
            event["content_chars"] -= len(prefix)
            break
    line["content"] = line["content"][len(prefix):]
    line["injected_prefix_stripped"] = True


def load_matrix(run_dir):
    frozen = pathlib.Path(run_dir) / "matrix.frozen.json"
    return json.loads((frozen if frozen.exists() else HERE / "matrix.json").read_text())


def load(run_dir):
    """Measurement rows not superseded, with metrics, proofs and admissibility."""
    run_dir = pathlib.Path(run_dir)
    matrix = load_matrix(run_dir)
    expected_path = run_dir / "prompts" / "expected.json"
    expected = json.loads(expected_path.read_text()) if expected_path.exists() else {}
    manifest = json.loads((run_dir / "prompts" / "prompts.json").read_text())
    kinds = {p["id"]: p["kind"] for p in manifest["prompts"]}
    tok = tokenizer()
    lines = read_results(run_dir / "results.jsonl")
    superseded = {(l["entry_key"], l["superseded_run_seq"]) for l in lines
                  if l.get("kind") == "superseded"}
    throttled = {(l["entry_key"], l["run_seq"], l.get("attempt")) for l in lines
                 if l.get("kind") == "unload" and l.get("thermal_after", {}).get("throttled")}
    rows, others = [], []
    for line in lines:
        if (line.get("entry_key"), line.get("run_seq")) in superseded:
            continue
        if line.get("kind") != "measure":
            others.append(line)
            continue
        line["prompt_kind"] = kinds.get(line["prompt"], "?")
        if line.get("status") == "ok":
            strip_injected_prefix(line, matrix["engines"][line["engine"]].get(
                "injected_content_prefix"))
            eos = matrix["engines"][line["engine"]].get("usage_counts_eos")
            line["m"] = derive(line, tok, eos)
        line["throttled"] = bool(line.get("thermal_before_load")) or (
            line.get("entry_key"), line.get("run_seq"), line.get("attempt")) in throttled
        rows.append(line)
    # Informative validation diagnostic (identical requests), and the per-load
    # "different nonce" probe, the only proof of no cache for llmd.
    probes, probe_ratios = cache_probes(rows)
    nonce_probes = {load_key(o): o.get("passed") for o in others if o.get("kind") == "nonce_probe"}
    for row in rows:
        if row.get("status") != "ok":
            row["admissibility"] = f"failed:{row.get('status')}"
            continue
        row["proofs"] = proofs(row, expected, nonce_probes)
        values = [row["proofs"][name] for name in REQUIRED]
        if row.get("ttft_only"):
            values.append(row["proofs"]["ttft_budget"])
        row["admissibility"] = ("validation_failed" if False in values
                                else "unverified" if None in values else "admissible")
    # Greedy identity is mandatory for every speculative config, tuning
    # included: the reference is the paired AR (same request), itself admissible.
    apply_identity(rows, pair_function(matrix))
    return rows, others, {"cache_probe_identical_requests": probes,
                          "cache_probe_ratios": probe_ratios,
                          "nonce_probes": [{k: o.get(k) for k in ("entry_key", "run_seq", "attempt",
                                                                  "doc", "ratio", "passed")}
                                           for o in others if o.get("kind") == "nonce_probe"]}


def obs_key(row):
    return (row["block"], row.get("seed"), row.get("repeat"))


def first_divergence(a, b):
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def pair_function(matrix):
    """AR reference of each speculative configuration, tuning included.

    In tuning, a candidate of a speculative family is compared with
    `tune-ref:<AR config>` (the family's `reference` key), measured in the same
    phase with the same nonces.
    """
    def pair_of(config):
        if config in SPEC_PAIRS:
            return SPEC_PAIRS[config]
        if config.startswith("tune:"):
            family = config.split(":")[1]
            reference = matrix["tuning"].get(family, {}).get("reference")
            return f"tune-ref:{reference}" if reference else None
        return None
    return pair_of


def request_key(row):
    return (row["phase"], row["prompt"], row["nonce"]) + obs_key(row)


def identity_checks(rows, pair_of):
    """(row, verdict) of the greedy speculative rows: true if the text is identical
    to an admissible AR reference, false if different, None if the reference is
    missing or not admissible."""
    rows = [row for row in rows if not row.get("ttft_only")]
    refs = {(row["config"],) + request_key(row): row for row in rows
            if row.get("status") == "ok" and row["sampling"] == "greedy"}
    for row in rows:
        base = pair_of(row["config"])
        if base is None or row.get("status") != "ok" or row["sampling"] != "greedy":
            continue
        ref = refs.get((base,) + request_key(row))
        if ref is None or ref.get("admissibility") != "admissible":
            yield row, None
        else:
            yield row, row["content"] == ref["content"]


def apply_identity(rows, pair_of):
    """Make every greedy speculative row without proven identity inadmissible."""
    for row, value in list(identity_checks(rows, pair_of)):
        row.setdefault("proofs", {})["greedy_identity"] = value
        if row["admissibility"] == "admissible" and value is not True:
            row["admissibility"] = "validation_failed" if value is False else "unverified"


def text_identity_report(rows, pair_of):
    """Identity rate, missing pairs and first divergences, per configuration."""
    rows = [row for row in rows if not row.get("ttft_only")]
    refs = {(row["config"],) + request_key(row): row for row in rows
            if row.get("status") == "ok" and row["sampling"] == "greedy"}
    report = {}
    for row in rows:
        base = pair_of(row["config"])
        if base is None or row.get("status") != "ok" or row["sampling"] != "greedy":
            continue
        stats = report.setdefault(row["config"], {"against": base, "pairs": 0, "identical": 0,
                                                  "missing_pair": 0, "first_divergences": []})
        ref = refs.get((base,) + request_key(row))
        if ref is None:
            stats["missing_pair"] += 1
            continue
        stats["pairs"] += 1
        div = first_divergence(row["content"], ref["content"])
        if div is None:
            stats["identical"] += 1
        else:
            stats["first_divergences"].append({"prompt": row["prompt"], "char": div})
    return report


def repeatability(rows):
    """Greedy, validation: identical requests (seeds 1 and 2) give the same text."""
    groups = {}
    for row in rows:
        if row.get("ttft_only"):
            continue
        if row.get("status") == "ok" and row["sampling"] == "greedy" and row["phase"] == "validate":
            groups.setdefault((row["config"], row["prompt"], row["nonce"]), []).append(row)
    result = {}
    for (config, prompt, _), group in groups.items():
        if len(group) < 2:
            continue
        stats = result.setdefault(config, {"groups": 0, "identical": 0, "divergent": []})
        stats["groups"] += 1
        if len({row["content"] for row in group}) == 1:
            stats["identical"] += 1
        else:
            stats["divergent"].append({"prompt": prompt, "char": first_divergence(
                group[0]["content"], group[1]["content"])})
    return result


def eos_table(rows):
    """Per engine, N_usage − |retok(text)| of the stopped and truncated requests."""
    table = {}
    for row in rows:
        if row.get("ttft_only"):
            continue
        m = row.get("m") or {}
        if m.get("n_usage") is None or m.get("n_retok") is None:
            continue
        entry = table.setdefault(row["engine"], {}).setdefault(m["finish_reason"], {})
        delta = str(m["n_usage"] - m["n_retok"])
        entry[delta] = entry.get(delta, 0) + 1
    return table


def geomean_of_medians(per_prompt):
    logs = [math.log(statistics.median(v)) for v in per_prompt.values()]
    return math.exp(sum(logs) / len(logs))


def observations(rows, metric):
    """{config: {prompt: {observation key: value}}} of the admissible rows."""
    table = {}
    for row in rows:
        if row.get("ttft_only") and (metric != "ttft_s" or not is_4k(row["prompt"])):
            continue
        value = (row.get("m") or {}).get(metric)
        if row.get("admissibility") != "admissible" or value is None:
            continue
        table.setdefault(row["config"], {}).setdefault(row["prompt"], {})[obs_key(row)] = value
    return table


def paired_bootstrap(a, b, rng, nested=False, planned=None):
    """Per-prompt paired ratio (medians over the common keys), geometric mean.

    95% CI: draw of the blocks (loads), then the prompts, then the keys of each
    drawn block. Publishes the available and missing pairs.
    """
    pairs = {p: {k: (a[p][k], b[p][k]) for k in set(a[p]) & set(b[p])}
             for p in set(a) & set(b)}
    pairs = {p: v for p, v in pairs.items() if v}
    missing_keys = {(p, k) for p in set(a) | set(b)
                    for k in set(a.get(p, {})) ^ set(b.get(p, {}))}
    missing = len(missing_keys if planned is None else missing_keys & planned)
    if not pairs:
        return None

    def ratio(selection):
        return statistics.median(x for x, _ in selection) / statistics.median(
            y for _, y in selection)

    prompts = sorted(pairs)
    point = math.exp(statistics.fmean(math.log(ratio(list(pairs[p].values())))
                                      for p in prompts))
    result = {"ratio": point, "ci": None, "n_prompts": len(prompts),
              "n_pairs": sum(len(v) for v in pairs.values()), "n_missing": missing}
    prompt_blocks = {p: {k[0] for k in pairs[p]} for p in prompts}
    # The plan decides the draw: in a crossed plan, lost pairs can leave a
    # prompt in a single block without making it nested.
    if nested and any(len(v) != 1 for v in prompt_blocks.values()):
        raise ValueError("bootstrap: mix of nested and crossed prompts")
    if nested:
        result["nested_blocks"] = len({k[0] for v in pairs.values() for k in v})
    if len(prompts) < 3:
        return result
    blocks = sorted({k[0] for v in pairs.values() for k in v})
    if nested and len(blocks) > 1:
        by_block = {block: [p for p in prompts if block in prompt_blocks[p]] for block in blocks}
        draws = []
        for _ in range(BOOTSTRAP):
            drawn_blocks = [rng.choice(blocks) for _ in blocks]
            logs = []
            for block in drawn_blocks:
                pool = by_block[block]
                for p in (rng.choice(pool) for _ in pool):
                    keys = list(pairs[p])
                    selection = [pairs[p][rng.choice(keys)] for _ in keys]
                    logs.append(math.log(ratio(selection)))
            draws.append(math.exp(statistics.fmean(logs)))
        result["ci"] = (percentile(draws, 0.025), percentile(draws, 0.975))
        return result
    # Historical crossed path: no draw added, same order and same seed.
    draws = []
    for _ in range(BOOTSTRAP):
        drawn_blocks = [rng.choice(blocks) for _ in blocks]
        logs = []
        for p in (rng.choice(prompts) for _ in prompts):
            selection = []
            for block in drawn_blocks:
                keys = [k for k in pairs[p] if k[0] == block]
                selection += [pairs[p][rng.choice(keys)] for _ in keys]
            if selection:
                logs.append(math.log(ratio(selection)))
        if logs:
            draws.append(math.exp(statistics.fmean(logs)))
    result["ci"] = (percentile(draws, 0.025), percentile(draws, 0.975))
    return result


def verdict(stat, higher_is_better=True):
    if stat is None:
        return "n/a"
    if stat["ci"] is None:
        return "indicative (fewer than 3 prompts)"
    low, high = stat["ci"]
    if low <= 1 <= high or (stat.get("nested_blocks") and abs(stat["ratio"] - 1) < PRACTICAL):
        return "indistinct"
    better = (low > 1) == higher_is_better
    notable = abs(stat["ratio"] - 1) >= PRACTICAL
    return ("better" if better else "worse") + (" (notable)" if notable else " (< 5 %)")


def fmt(stat, approx=False):
    if stat is None:
        return "n/a"
    ci = stat["ci"]
    ci_text = f" [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else ""
    if stat.get("nested_blocks") == 3 and ci:
        ci_text += " approximate CI (3 blocks)"
    mark = "≈" if approx else ""
    return f"{mark}{stat['ratio']:.2f}×{ci_text} ({stat['n_pairs']} pairs, {stat['n_missing']} missing)"


# (metric, higher is better, label, compared as a ratio)
METRICS = [("delivery_tok_s", True, "delivery throughput (tok/s)", True),
           ("ttft_s", False, "TTFT (s)", True),
           ("latency_L_s", False, "latency to L common tokens (s)", True),
           ("total_s", False, "total latency, natural length (s), descriptive", False)]


def add_common_length(rows):
    """L = shortest exact output of the prompt in the group; time of the L-th token."""
    rows = [row for row in rows if not row.get("ttft_only")]
    lengths = {}
    for row in rows:
        m = row.get("m") or {}
        if row.get("admissibility") == "admissible" and m.get("t_at_token_s"):
            key = (row["phase"], row["prompt"])
            lengths[key] = min(lengths.get(key, 10**9), len(m["t_at_token_s"]))
    for row in rows:
        m = row.get("m") or {}
        common = lengths.get((row["phase"], row["prompt"]))
        # Same rows as those that set L: a rejected output (shorter than L)
        # does not get one.
        if (row.get("admissibility") == "admissible" and m.get("t_at_token_s") and common
                and len(m["t_at_token_s"]) >= common):
            m["latency_L_s"] = m["t_at_token_s"][common - 1]
            m["common_length"] = common


def approx_configs(rows):
    return {row["config"] for row in rows if row.get("admissibility") == "admissible"
            and not row.get("ttft_only")
            and not (row.get("m") or {}).get("exact")}


def planned_keys(run_dir):
    """Planned keys, probes included; only counterparts are comparable."""
    keys = {}
    for path in sorted(pathlib.Path(run_dir).glob("plan*.json")):
        for entry in json.loads(path.read_text())["entries"]:
            for request in entry["requests"]:
                keys.setdefault((entry["phase"], entry["config"]), set()).add(
                    (request["prompt"], obs_key(dict(request, block=entry["block"]))))
    return keys


def tables(rows, reference, nested_phases=frozenset(), planned=None):
    rng = random.Random(BOOTSTRAP_SEED)
    add_common_length(rows)
    lines = []
    for group in sorted({(r["phase"], r["prompt_kind"]) for r in rows}):
        grows = [r for r in rows if (r["phase"], r["prompt_kind"]) == group]
        # ≈ per group: an approximate request from another phase does not mark this one.
        approx = approx_configs(grows)
        configs = sorted({r["config"] for r in grows})
        label = f"{group[0]} / {group[1]}"

        def common_keys(a, b):
            if planned is not None:
                return planned.get((group[0], a), set()) & planned.get((group[0], b), set())
            # The logs alone can also tell one-sided probes apart.
            if any(r.get("ttft_only") for r in grows):
                return ({(r["prompt"], obs_key(r)) for r in grows if r["config"] == a}
                        & {(r["prompt"], obs_key(r)) for r in grows if r["config"] == b})
            return None

        for metric, higher, title, compared in METRICS:
            table = observations(grows, metric)
            lines.append(f"\n### {label} — {title}\n")
            if not compared:
                lines.append("| config | median | median N | requests |")
                lines.append("|---|---|---|---|")
                n_table = observations(grows, "n_text")
                for config in configs:
                    values = [v for p in table.get(config, {}).values() for v in p.values()]
                    ns = [v for p in n_table.get(config, {}).values() for v in p.values()]
                    if values:
                        lines.append(f"| {config} | {statistics.median(values):.2f} | "
                                     f"{statistics.median(ns):.0f} | {len(values)} |")
                continue
            lines.append(f"| config | median | ratio to {reference} [95% CI] | verdict |")
            lines.append("|---|---|---|---|")
            for config in configs:
                values = [v for p in table.get(config, {}).values() for v in p.values()]
                if not values:
                    lines.append(f"| {config} | n/a | n/a | n/a |")
                    continue
                is_approx = metric == "delivery_tok_s" and (config in approx or reference in approx)
                stat = None
                if config != reference and reference in table:
                    stat = paired_bootstrap(table[config], table[reference], rng,
                                            nested=group[0] in nested_phases,
                                            planned=common_keys(config, reference))
                mark = "≈" if is_approx else ""
                lines.append(f"| {config} | {mark}{statistics.median(values):.2f} | "
                             f"{fmt(stat, is_approx) if stat else '—'} | "
                             f"{verdict(stat, higher) if stat else '—'} |")
        spec = [c for c in configs if SPEC_PAIRS.get(c) in configs]
        if spec:
            compared = [m for m in METRICS if m[3]]
            lines.append(f"\n### {label} — T2, speculative gain against the same engine's AR\n")
            lines.append("| config | against | " + " | ".join(m[2] for m in compared) + " |")
            lines.append("|---|---|" + "---|" * len(compared))
            for config in spec:
                cells = []
                for metric, _, _, _ in compared:
                    table = observations(grows, metric)
                    is_approx = metric == "delivery_tok_s" and (
                        config in approx or SPEC_PAIRS[config] in approx)
                    cells.append(fmt(paired_bootstrap(table.get(config, {}),
                                                      table.get(SPEC_PAIRS[config], {}), rng,
                                                      nested=group[0] in nested_phases,
                                                      planned=common_keys(config, SPEC_PAIRS[config])),
                                     is_approx))
                lines.append(f"| {config} | {SPEC_PAIRS[config]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def drift(rows, nested_phases=frozenset()):
    """Drift of log(throughput) by rank in the block and by time, per config.

    Only observations of the same workload are compared: each group (config,
    phase, prompt, sampling) is centered on its mean, then the common
    within-group slope is estimated. Prompt, context, phase and sampling
    effects therefore cannot pass for drift.
    """
    groups = {}
    for r in rows:
        if r.get("ttft_only"):
            continue
        if r.get("admissibility") == "admissible" and (r.get("m") or {}).get("delivery_tok_s"):
            key = (r["config"], r["phase"], r["prompt"], r["sampling"])
            groups.setdefault(key, []).append(
                (r["position"], r["t0_wall"] / 3600, math.log(r["m"]["delivery_tok_s"])))
    result = {}
    for config in sorted({key[0] for key in groups}):
        if not any(len(points) >= 2 for key, points in groups.items() if key[0] == config):
            result[config] = {"status": "not computable",
                              "reason": "no repeat of the same prompt at comparable load"}
            positions = {}
            for row in rows:
                if (row["config"] != config or row["phase"] not in nested_phases
                        or row.get("ttft_only") or not row.get("sensors")):
                    continue
                sensor = row["sensors"]
                values = positions.setdefault(row["position"], {"temp": [], "freq": []})
                for source, target in (("gpu_temp_c_mean", "temp"),
                                       ("gpu_freq_mhz_median", "freq")):
                    if sensor.get(source) is not None:
                        values[target].append(sensor[source])
            summary = {str(position): {
                "gpu_temp_c_mean": statistics.fmean(v["temp"]) if v["temp"] else None,
                "gpu_freq_mhz_median": statistics.median(v["freq"]) if v["freq"] else None}
                for position, v in sorted(positions.items()) if v["temp"] or v["freq"]}
            if summary:
                result[config]["sensors_by_position"] = summary
            continue
        entry = {}
        for name, index in (("rank", 0), ("hour", 1)):
            sxy = sxx = 0.0
            spans = []
            for key, points in groups.items():
                if key[0] != config or len(points) < 2:
                    continue
                mx = statistics.fmean(p[index] for p in points)
                my = statistics.fmean(p[2] for p in points)
                sxy += sum((p[index] - mx) * (p[2] - my) for p in points)
                sxx += sum((p[index] - mx) ** 2 for p in points)
                spans.append(max(p[index] for p in points) - min(p[index] for p in points))
            if sxx == 0 or not spans:
                continue
            slope = sxy / sxx
            change = math.exp(slope * max(spans)) - 1
            entry[name] = {"slope_log_per_unit": slope, "change_over_span": change,
                           "groups": len(spans), "flag": abs(change) > PRACTICAL}
        if entry:
            result[config] = entry
    return result


GAP_BINS_MS = (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500)


def gap_histogram(rows):
    """Gaps between output events per engine and per config (`ok` requests).

    Used to judge event batching (TCP_NODELAY, buffering): near-zero gaps after
    a long gap signal events delivered together.
    """
    hist = {}
    for row in rows:
        if row.get("status") != "ok" or row.get("ttft_only"):
            continue
        times = [e["t_ns"] for e in row["events"]
                 if e.get("content_chars", 0) + e.get("reasoning_chars", 0) > 0]
        for scope in (row["engine"], row["config"]):
            entry = hist.setdefault(scope, {f"<{b}ms": 0 for b in GAP_BINS_MS} | {">=500ms": 0})
            for a, b in zip(times, times[1:]):
                gap = (b - a) / 1e6
                label = next((f"<{edge}ms" for edge in GAP_BINS_MS if gap < edge), ">=500ms")
                entry[label] += 1
    return hist


def int_lists(value):
    """All integer lists of a JSON document (looking for ids in /slots)."""
    if isinstance(value, list):
        if value and all(isinstance(item, int) for item in value):
            yield value
        for item in value:
            yield from int_lists(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from int_lists(item)


def slots_qualification(rows, others, expected):
    """llama.cpp: does /slots carry the request ids, and do they equal the reconstruction?"""
    from prompts import fnv1a64

    result = []
    for probe in (o for o in others if o.get("kind") == "slots_probe"):
        status, body = probe.get("slots") or (None, None)
        same = [r for r in rows if r.get("entry_key") == probe.get("entry_key")
                and r.get("run_seq") == probe.get("run_seq") and r.get("status") == "ok"]
        fingerprints = {fnv1a64(ids) for ids in int_lists(body)}
        entry = {"entry_key": probe.get("entry_key"), "http_status": status,
                 "int_lists": len(fingerprints)}
        if same:
            exp = expected.get(f"{same[0]['prompt']}|{same[0]['nonce']}", {})
            reconstruction = (same[0].get("ingest") or {}).get("prompt_fnv1a64")
            entry["slots_has_expected_ids"] = exp.get("fnv1a64") in fingerprints
            entry["reconstruction_equals_expected"] = reconstruction == exp.get("fnv1a64")
        result.append(entry)
    return result


def memory_summary(rows):
    summary = {}
    for row in rows:
        m = row.get("m") or {}
        if row.get("admissibility") != "admissible" or row.get("ttft_only"):
            continue
        entry = summary.setdefault(row["config"], {"prefill": [], "decode": [], "lifetime": []})
        for key, name in (("mem_prefill_max", "prefill"), ("mem_decode_max", "decode"),
                          ("mem_lifetime_max", "lifetime")):
            if m.get(key):
                entry[name].append(m[key])
    return {config: {name: (max(values) / 1e9 if values else None) for name, values in e.items()}
            for config, e in summary.items()}


def admissibility_summary(rows):
    summary = {}
    for row in rows:
        entry = summary.setdefault(row["config"], {"total": 0, "by_status": {}, "failed_proofs": {},
                                                   "approx": 0, "throttled": 0, "short": 0})
        entry["total"] += 1
        entry["by_status"][row["admissibility"]] = entry["by_status"].get(row["admissibility"], 0) + 1
        for name, value in (row.get("proofs") or {}).items():
            if value is not True:
                entry["failed_proofs"].setdefault(f"{name}={value}", []).append(row["prompt"])
        m = row.get("m") or {}
        if row.get("ttft_only"):
            entry["ttft_only"] = entry.get("ttft_only", 0) + 1
        elif row.get("status") == "ok":
            entry["approx"] += not m.get("exact")
            entry["short"] += (m.get("n_usage") or 0) < 300
        entry["throttled"] += row.get("throttled", False)
    return summary


LOG_PATTERNS = ("bench-launch", "bench-env", "MTP actif", "drafter DFlash", "n_ctx", "n_batch",
                "n_ubatch", "flash_attn", "type_k", "type_v", "spec", "draft", "n_max",
                "backend_sampling", "checkpoint", "warn", "error", "fail")


def log_flags(loads):
    """Useful lines of the load logs: settings actually read, not requested."""
    flags = {}
    for load_line in loads:
        path = pathlib.Path(load_line.get("log", "")).expanduser()
        if not path.is_file():
            continue
        lines = []
        for line in path.read_text(errors="replace").splitlines():
            lowered = line.lower()
            if any(pattern.lower() in lowered for pattern in LOG_PATTERNS) and line not in lines:
                lines.append(line.strip()[:300])
        flags[f"{load_line['entry_key']}|r{load_line['run_seq']}|a{load_line['attempt']}"] = lines[:60]
    return flags


def _self_check():
    class Tok:
        """One character = one token, except "ab" which merges."""

        def encode(self, text, add_special_tokens=False):
            class Out:
                ids = list(text.replace("ab", "\0"))
            return Out()

    def line(texts, n_usage, finish="stop"):
        events = [{"t_ns": (i + 1) * 10**9, "content_chars": len(t), "reasoning_chars": 0,
                   "text": t} for i, t in enumerate(texts)]
        return {"events": events, "usage": {"completion_tokens": n_usage},
                "finish_reason": finish}

    tok = Tok()
    injected = line(["<t>x", "y"], 3)
    injected["content"] = "<t>xy"
    strip_injected_prefix(injected, "<t>")
    assert injected["content"] == "xy" and injected["events"][0]["text"] == "x"
    assert derive(injected, tok, True)["exact"]
    m = derive(line(["x", "y", "z"], 4), tok, True)
    assert m["exact"] and m["k"] == 1 and m["delivery_tok_s"] == 1.0
    # Burst: two events for three tokens ("y", then "zw"); counted exactly,
    # the two tokens of the second event share its timestamp.
    m = derive(line(["y", "zw"], 3), tok, False)
    assert m["exact"] and m["event_tokens_max"] == 2 and m["k"] == 1
    assert m["t_at_token_s"] == [1.0, 2.0, 2.0] and m["delivery_tok_s"] == 2.0
    # Burst at the head: k = 2, throughput over the single following token.
    m = derive(line(["yz", "w"], 3), tok, False)
    assert m["exact"] and m["k"] == 2 and m["delivery_tok_s"] == 1.0
    # Sum different from the engine's count: never exact.
    assert not derive(line(["y", "zw"], 4), tok, False)["exact"]
    # Unknown EOS convention: never exact.
    assert not derive(line(["x", "y"], 2), tok, None)["exact"]
    # "a" + "b" merged into one token: cumulative counting sees it (0 at the 2nd).
    assert not derive(line(["a", "b", "c"], 2), tok, False)["exact"]
    a = {"p1": {(0, None, 0): 2.0, (1, None, 0): 2.0},
         "p2": {(0, None, 0): 4.0, (1, None, 0): 4.0},
         "p3": {(0, None, 0): 1.0, (1, None, 0): 1.0}}
    b = {p: {k: v / 2 for k, v in values.items()} for p, values in a.items()}
    b["p3"][(1, None, 1)] = 0.5
    stat = paired_bootstrap(a, b, random.Random(1))
    assert abs(stat["ratio"] - 2.0) < 1e-9 and stat["ci"] == (2.0, 2.0)
    assert stat["n_pairs"] == 6 and stat["n_missing"] == 1
    assert verdict(stat) == "better (notable)"
    assert first_divergence("abc", "abd") == 2 and first_divergence("ab", "ab") is None
    row = {"prompt": "p", "nonce": "n", "engine": "llama", "usage": {
        "completion_tokens": 3, "prompt_tokens": 10}, "timings": {"cache_n": 4},
        "ingest": {"prompt_fnv1a64": "aa"}, "events": [{"content_chars": 2}]}
    checks = proofs(row, {"p|n": {"prompt_tokens": 10, "fnv1a64": "aa"}}, {})
    assert checks == {"usage": True, "output": True, "prompt_tokens": True, "ids": True,
                      "no_reuse": False}
    # Empty response: failure, whether the engine reports zero tokens or no text.
    assert proofs(dict(row, events=[]), {}, {})["output"] is False
    assert proofs(dict(row, usage={"completion_tokens": 0, "prompt_tokens": 10}),
                  {}, {})["output"] is False
    row = {"prompt": "p", "nonce": "n", "engine": "llmd", "usage": {
        "completion_tokens": 3, "prompt_tokens": 10}, "ingest": {"kind": "offline"}}
    exp = {"p|n": {"prompt_tokens": 10, "fnv1a64": "aa", "llmd_offline_fnv1a64": "aa"}}
    assert proofs(row, exp, {})["no_reuse"] is None
    row.update(entry_key="k", run_seq=1, attempt=0)
    assert proofs(row, exp, {("k", 1, 0): True})["no_reuse"] is True
    assert proofs(row, exp, {("k", 1, 0): False})["no_reuse"] is False
    assert proofs(row, exp, {("k", 1, 1): True})["no_reuse"] is None
    # Astra v4-2: the timing diagnostic does not replace a missing counter outside llmd.
    for engine in ("saragossa", "llama", "mlx"):
        other = dict(row, engine=engine, ingest={"kind": "log", "prompt_fnv1a64": "aa"})
        assert proofs(other, exp, {("k", 1, 0): True})["no_reuse"] is None

    def greedy(config, content, admissibility="admissible", phase="eval-S"):
        return {"config": config, "content": content, "admissibility": admissibility,
                "status": "ok", "sampling": "greedy", "phase": phase, "prompt": "p",
                "nonce": "n", "block": 0, "seed": None, "repeat": 0, "proofs": {}}

    pair_of = pair_function({"tuning": {"sar-mtp": {"reference": "sar-ar"}}})
    # Astra v4-1a: speculative without an AR reference -> unverified.
    alone = [greedy("sar-mtp", "abc")]
    apply_identity(alone, pair_of)
    assert alone[0]["admissibility"] == "unverified"
    # AR reference itself unverified -> unverified.
    weak = [greedy("sar-ar", "abc", "unverified"), greedy("sar-mtp", "abc")]
    apply_identity(weak, pair_of)
    assert weak[1]["admissibility"] == "unverified"
    # Astra v4-1b: tuning candidate diverging from its reference -> validation_failed.
    tune = [greedy("tune-ref:sar-ar", "abc", phase="tune"),
            greedy("tune:sar-mtp:1", "abd", phase="tune"),
            greedy("tune:sar-mtp:0", "abc", phase="tune")]
    apply_identity(tune, pair_of)
    assert [r["admissibility"] for r in tune] == ["admissible", "validation_failed", "admissible"]
    # Astra v4-3: rejected output shorter than L -> no IndexError, no L.
    short = greedy("sar-mtp", "a", "validation_failed")
    short["m"] = {"t_at_token_s": [1.0]}
    long = greedy("sar-ar", "abcd")
    long["m"] = {"t_at_token_s": [1.0, 2.0, 3.0, 4.0]}
    add_common_length([long, short])
    assert long["m"]["latency_L_s"] == 4.0 and "latency_L_s" not in short["m"]
    # Astra v4-6: constant throughput per prompt (100 short, 50 long) -> no drift.
    drift_rows = []
    for position, (prompt, rate) in enumerate([("court", 100), ("court", 100),
                                               ("long", 50), ("long", 50)]):
        drift_rows.append({"config": "c", "phase": "x", "prompt": prompt, "sampling": "greedy",
                           "admissibility": "admissible", "position": position,
                           "t0_wall": position * 3600, "m": {"delivery_tok_s": rate}})
    assert all(not v["flag"] and abs(v["change_over_span"]) < 1e-9
               for v in drift(drift_rows)["c"].values())
    # Nested plan without repeats: the absence of an estimate is not a zero slope.
    nested = [dict(r, prompt=f"p{i}") for i, r in enumerate(drift_rows)]
    assert drift(nested)["c"] == {
        "status": "not computable",
        "reason": "no repeat of the same prompt at comparable load"}
    _bootstrap_check()
    _ttft_check()


def _bootstrap_check():
    """Crossed reference before modification, nested effect and mix rejected."""
    a = {f"p{p}": {(b, 11, r): (p + 1) * (b + 2) + r
                   for b in range(3) for r in range(2)} for p in range(4)}
    b = {p: {k: v / (1.2 + k[0] / 10 + int(p[1:]) / 20) for k, v in vals.items()}
         for p, vals in a.items()}
    rng = random.Random(17)
    assert paired_bootstrap(a, b, rng) == {
        "ratio": 1.3756205489812807, "ci": (1.236812780528175, 1.5119264488002242),
        "n_prompts": 4, "n_pairs": 24, "n_missing": 0}
    assert rng.random() == 0.015817104630740264
    # Each block carries its own effect: 1, 2, 4. With three drawn blocks,
    # the 2.5% tails are the draws of three times 1 or three times 4.
    b = {f"p{block}-{p}": {(block, 11, r): 3.0 + p + r for r in range(2)}
         for block in range(3) for p in range(3)}
    a = {p: {k: v * 2**k[0] for k, v in vals.items()} for p, vals in b.items()}
    stat = paired_bootstrap(a, b, random.Random(17), nested=True)
    assert abs(stat["ratio"] - 2.0) < 1e-9 and stat["ci"] == (1.0, 4.0)
    assert stat["n_prompts"] == 9 and stat["n_pairs"] == 18 and stat["n_missing"] == 0
    assert stat["nested_blocks"] == 3 and "approximate CI (3 blocks)" in fmt(stat)
    small = dict(stat, ratio=1.02, ci=(1.01, 1.03))
    assert verdict(small) == "indistinct"
    assert verdict(dict(small, nested_blocks=0)) == "better (< 5 %)"
    assert verdict(dict(small, ratio=1.08, ci=(1.06, 1.1))) == "better (notable)"
    assert verdict(dict(small, ratio=0.92, ci=(0.90, 0.94))) == "worse (notable)"
    assert verdict(dict(small, ratio=1.08, ci=(0.99, 1.1))) == "indistinct"
    assert "approximate CI" not in fmt(dict(small, nested_blocks=0))
    # Rejected even below the three-prompt threshold and before any draw.
    for count in (2, 3):
        mixed = {p: dict(a[p]) for p in list(a)[:count]}
        mixed[next(iter(mixed))][(1, 11, 0)] = 3.0
        rng = random.Random(17)
        state = rng.getstate()
        try:
            paired_bootstrap(mixed, mixed, rng, nested=True)
            raise AssertionError("mixed bootstrap accepted")
        except ValueError as error:
            assert "mix" in str(error)
        assert rng.getstate() == state
    # Crossed plan with lost pairs (real case from night 5): accepted.
    lost = {"p0": {(0, 11, 0): 2.0}, "p1": {(0, 11, 0): 3.0, (1, 11, 0): 3.0},
            "p2": {(1, 11, 0): 4.0, (2, 11, 0): 4.0}}
    assert paired_bootstrap(lost, lost, random.Random(17))["ci"] == (1.0, 1.0)


def _ttft_check():
    """8-token probes: same proofs, TTFT only and no effect on L."""
    import copy
    import tempfile
    from unittest.mock import patch

    short = {"kind": "measure", "phase": "eval-S", "block": 0, "config": "sar-ar",
             "prompt": "code4k-1", "nonce": "n", "seed": None, "repeat": 1,
             "status": "ok", "sampling": "greedy", "engine": "saragossa",
             "ttft_only": True, "max_tokens": 8, "body_params": {"max_tokens": 8},
             "events": [{"t_ns": (i + 1) * 10**9, "text": "x", "content_chars": 1}
                        for i in range(8)],
             "usage": {"completion_tokens": 8, "prompt_tokens": 4096},
             "content": "x" * 8, "finish_reason": "length",
             "ingest": {"prompt_fnv1a64": "f", "reused_prefix_tokens": "0"}}
    expected = {"code4k-1|n": {"prompt_tokens": 4096, "fnv1a64": "f"}}
    assert all(proofs(short, expected, {}).values())
    assert not proofs(dict(short, body_params={"max_tokens": 400}), expected, {})["ttft_budget"]
    assert not proofs(dict(short, events=[]), expected, {})["output"]
    matrix = {"engines": {"saragossa": {"usage_counts_eos": False}}, "tuning": {}}
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "prompts").mkdir()
        (root / "prompts/prompts.json").write_text(json.dumps({"prompts": [
            {"id": "code4k-1", "kind": "code"}]}))
        (root / "prompts/expected.json").write_text(json.dumps(expected))
        bad = copy.deepcopy(short)
        bad["ingest"]["reused_prefix_tokens"] = "1"
        (root / "results.jsonl").write_text("\n".join(json.dumps(r) for r in (short, bad)))
        with (patch(__name__ + ".tokenizer", return_value=None),
              patch(__name__ + ".load_matrix", return_value=matrix)):
            rows, _, _ = load(root)
    assert [r["admissibility"] for r in rows] == ["admissible", "validation_failed"]
    short = rows[0]
    assert short["m"]["ttft_s"] == 1.0
    assert not {"delivery_tok_s", "t_at_token_s", "total_s", "latency_L_s"} & short["m"].keys()
    assert observations([short], "ttft_s") == {"sar-ar": {"code4k-1": {(0, None, 1): 1.0}}}
    # Even an old row enriched with metrics cannot contaminate the aggregates.
    short["m"].update(delivery_tok_s=10000, total_s=8, t_at_token_s=list(range(1, 9)))
    for metric in ("delivery_tok_s", "latency_L_s", "total_s", "n_usage"):
        assert observations([short], metric) == {}
    long = dict(short, ttft_only=False, repeat=0,
                m={"exact": True, "t_at_token_s": list(range(1, 401))})
    add_common_length([long, short])
    assert long["m"]["common_length"] == 400 and "latency_L_s" not in short["m"]
    assert approx_configs([long, short]) == set()
    other = dict(short, config="mlx-ar", content="other output")
    assert text_identity_report([long, short, other], CROSS_PAIRS.get) == {}
    speculative = dict(short, config="sar-mtp")
    assert list(identity_checks([short, speculative], SPEC_PAIRS.get)) == []
    assert drift([short]) == memory_summary([short]) == gap_histogram([short]) == {}
    a = {"code4k-1": {(0, None, 0): 1, (0, None, 1): 2, (0, None, 2): 3}}
    b = {"code4k-1": {(0, None, 0): 1}}
    expected_pairs = {("code4k-1", (0, None, 0))}
    assert paired_bootstrap(a, b, random.Random(1), planned=expected_pairs)["n_missing"] == 0
    expected_pairs.add(("code4k-1", (0, None, 1)))
    assert paired_bootstrap(a, b, random.Random(1), planned=expected_pairs)["n_missing"] == 1
    measured = [dict(long, prompt=f"p{i}", position=i % 2, t0_wall=i,
                     sensors={"gpu_temp_c_mean": 40 + i, "gpu_freq_mhz_median": 800 + 100*i},
                     m={"delivery_tok_s": 30}) for i in range(3)]
    diagnostic = drift(measured, {"eval-S"})["sar-ar"]["sensors_by_position"]
    assert diagnostic == {"0": {"gpu_temp_c_mean": 41, "gpu_freq_mhz_median": 900},
                          "1": {"gpu_temp_c_mean": 41, "gpu_freq_mhz_median": 900}}
    assert "sensors_by_position" not in drift(measured)["sar-ar"]
    for row in measured:
        row.pop("sensors")
    assert drift(measured, {"eval-S"}) == drift(measured)
    summary = admissibility_summary([short])["sar-ar"]
    assert summary["ttft_only"] == 1 and summary["short"] == summary["approx"] == 0


if __name__ == "__main__":
    _self_check()
    if len(sys.argv) < 2:
        print("analyze: auto-test ok")
        raise SystemExit(0)
    run_dir = pathlib.Path(sys.argv[1])
    reference = sys.argv[2] if len(sys.argv) > 2 else "llkm-ar"
    rows, others, probes = load(run_dir)
    nested_phases = {phase for phase, spec in load_matrix(run_dir)["phases"].items()
                     if spec.get("prompt_sets")}
    loads = [o for o in others if o.get("kind") == "load"]
    report = {
        "admissibility": admissibility_summary(rows),
        **probes,
        "eos": eos_table(rows),
        "integrity": text_identity_report(rows, pair_function(load_matrix(run_dir))),
        "cross_engine_text_identity_informative": text_identity_report(rows, CROSS_PAIRS.get),
        "repeatability": repeatability(rows),
        "drift": drift(rows, nested_phases),
        "gap_histogram": gap_histogram(rows),
        "ids_nature": IDS_NATURE,
        "slots_qualification": slots_qualification(
            rows, others, json.loads((run_dir / "prompts" / "expected.json").read_text())
            if (run_dir / "prompts" / "expected.json").exists() else {}),
        "memory_gb": memory_summary(rows),
        "argmax_checks": [o for o in others if o.get("kind") == "argmax_check"],
        "loads": loads,
        "log_flags": log_flags(loads),
    }
    (run_dir / "analysis.json").write_text(json.dumps(report, indent=1, ensure_ascii=False,
                                                      default=str))
    # Tables first: they compute latency_L_s, published afterwards per request.
    (run_dir / "tables.md").write_text(tables(rows, reference, nested_phases, planned_keys(run_dir)))
    keep = ("phase", "block", "config", "prompt", "prompt_kind", "seed", "repeat", "status",
            "admissibility", "throttled", "proofs", "request_id")
    per_request = [{k: r.get(k) for k in keep}
                   | ({"ttft_only": True, "max_tokens": r["max_tokens"]}
                      if r.get("ttft_only") else {})
                   | {k: v for k, v in (r.get("m") or {}).items() if k != "t_at_token_s"}
                   for r in rows]
    (run_dir / "per_request.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in per_request) + "\n")
    print(json.dumps({k: report[k] for k in ("admissibility", "nonce_probes", "eos",
                                             "integrity", "repeatability")},
                     indent=1, ensure_ascii=False))
