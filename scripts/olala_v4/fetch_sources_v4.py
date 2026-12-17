# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub==1.31.0", "jinja2==3.1.6", "numpy==2.5.5",
#                 "pyarrow==26.0.1", "tokenizers==0.23.3"]
# ///
"""Fetch independent Olala v4 sources into DIR/sources.jsonl.

Run with uv run --script scripts/olala_v4/fetch_sources_v4.py DIR --seed N.
Six immutable public shards total about 2.06 GB (2 GiB payload ceiling).
Keep DIR outside the repository. It also holds the Hub cache. No model
weights or remote Python code are loaded. Row numbers are zero-based in
the named file. Excerpts always start at the beginning of a document or
its first user turn. No generated continuations, joins or repeated windows.

Before publication, exercise the builder's default pilot and a disjoint
hold-out with the same seed. Increase --per-stratum for a larger design.
"""

import argparse
from datetime import date
import gzip
import heapq
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import NamedTuple
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v4 as build
from common import DOMAINS, MODEL, PINS, encoded, parse, require, sha, write_new


class Shard(NamedTuple):
    domain: str
    dataset: str
    revision: str
    file: str


CODE = "kenhktsui/github-code-permissive-sample"
CODE_REV = "44833802801267f90fad0a159c21f77bdc360350"
SHARDS = (
    Shard("prose", "PleIAs/French-PD-Books", "21abfb3f646a0f1846175c63709913a51abc9bcb",
          "gallica_mono_1.parquet"),
    Shard("prose", "PleIAs/German-PD", "c0bff201d12fd47d4ac05737a394481680dfee21",
          "german_pd_0.parquet"),
    Shard("code", CODE, CODE_REV, "data/train-00022-of-00038.parquet"),
    Shard("code", CODE, CODE_REV, "data/train-00030-of-00038.parquet"),
    Shard("chat", "TheChatArchive/TCA-001", "9a12c781472cb57aad25e402b2e08fa1738ef476",
          "train.jsonl.gz"),
    Shard("tools", "valiere/ISETrace", "0b600c61c877b9acdc090a54aed55ec40570ce85",
          "trajectories/trajectories-00007.jsonl"),
)
MAX_BYTES = 2 * 1024**3
LONG_CHARS = 160_000
SHORT_CHARS = 24_000
# The model card dates the end of post-training to April 2026.
CUTOFF = date(2026, 4, 30)
CODE_LICENSES = ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0")
CHAT_LICENSES = ("MIT", "Apache-2.0", "CC-BY-4.0")


def download(root, budget):
    """Check all sizes before fetching any payload, including on a warm cache."""
    require(0 < budget <= MAX_BYTES, "invalid download budget")
    from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

    plan = []
    total = 0
    for shard in SHARDS:
        request = dict(repo_id=shard.dataset, repo_type="dataset", filename=shard.file,
                       revision=shard.revision)
        meta = get_hf_file_metadata(hf_hub_url(**request), token=False)
        require(meta.commit_hash == shard.revision and meta.size and meta.size > 0
                and meta.etag and len(meta.etag) == 64, f"unverified Hub metadata: {shard}")
        total += meta.size
        require(total <= budget, f"shards exceed {budget} bytes at {shard.file}")
        plan.append((shard, request, meta))
    print(f"{total:,} bytes of pinned files (including cached files)", flush=True)
    for shard, request, meta in plan:
        path = Path(hf_hub_download(**request, cache_dir=root / "downloads", token=False))
        require(path.stat().st_size == meta.size and sha(path) == meta.etag,
                f"size or SHA-256 mismatch: {shard.file}")
        yield shard, path


def rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(batch_size=32, use_threads=False):
                yield from batch.to_pylist()
    else:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
            for line in f:
                yield parse(line)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class Overlap:
    """Reject any shared 48-character window, or a whole shorter prompt.

    Work on content, excluding the common chat template. Character windows
    also cover CJK and source code with no space-delimited words.
    """

    width = 48

    def __init__(self, cases):
        self.grams, self.short = set(), set()
        for case in cases:
            if case["kind"] == "chat":
                parts = [m["content"] for m in case["messages"]]
                # Check individual user requests even when their neighbours
                # differ. Ignore tiny fragments of multi-turn conversations.
                for turn in case["messages"]:
                    s = normalize(turn["content"])
                    if turn["role"] == "user" and 12 <= len(s) < self.width:
                        self.short.add(s)
            else:
                parts = [case["text"]]
            content = normalize(" ".join(parts))
            require(content, "empty v3 prompt")
            if len(content) < self.width:
                self.short.add(content)
            for part in parts:
                self.grams.update(self.windows(normalize(part)))

    def windows(self, text):
        for i in range(len(text) - self.width + 1):
            yield text[i:i + self.width]

    def matches(self, text):
        text = normalize(text)
        return any(s in text for s in self.short) or not self.grams.isdisjoint(self.windows(text))


def load_template(model):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    path = model / "chat_template.jinja"
    require(sha(path) == PINS[path.name], "wrong chat template")
    # Generation tags annotate token masks only. Use the reference template
    # itself for channels, tool XML, result metadata and stripped reasoning.
    source = path.read_text(encoding="utf-8").replace("{% generation %}", "")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda obj: json.dumps(obj, ensure_ascii=False, allow_nan=False)
    return env.from_string(source.replace("{% endgeneration %}", ""))


def transcript(messages, template, tools):
    turns = []
    pending = set()
    for message in messages:
        role = message["role"]
        if not turns and role == "system":
            continue
        if role not in ("user", "assistant", "tool") or (not turns and role != "user"):
            return None
        content = message.get("content") or ""
        if not isinstance(content, str) or any(
                marker in content for marker in ("<|im_start|>", "<|channel_start|>")):
            return None
        turn = dict(role=role, content=content)
        if role == "tool":
            key = message.get("tool_call_id")
            if key not in pending:
                return None
            pending.remove(key)
            turn.update(tool_call_id=key, name=message.get("name"))
        elif message.get("tool_calls"):
            if not tools or role != "assistant":
                return None
            calls = []
            for call in message["tool_calls"]:
                fn = call["function"]
                args = fn["arguments"]
                if isinstance(args, str):
                    try:
                        args = parse(args)
                    except ValueError:
                        return None
                if not isinstance(args, dict) or not call.get("id") or call["id"] in pending:
                    return None
                pending.add(call["id"])
                calls.append(dict(id=call["id"], function=dict(name=fn["name"], arguments=args)))
            turn["tool_calls"] = calls
        turns.append(turn)
    if pending or not turns:
        return None
    if tools and not any(t["role"] == "tool" for t in turns):
        return None
    if not tools and (sum(t["role"] == "user" for t in turns) < 2 or
                      not any(t["role"] == "assistant" for t in turns)):
        return None
    return build.transcript(template.render(messages=turns, add_generation_prompt=False))


def document(shard, index, row, template):
    extra = {}
    if shard.domain == "prose":
        if shard.dataset == "PleIAs/French-PD-Books":
            key, text = row["file_id"], row["complete_text"]
            extra.update(language="fr", date=row["date"])
        else:
            key, text = row["identifier"], row["text"]
            extra.update(language="de", date=row["publication_date"])
        license_id = "Public Domain"
    elif shard.domain == "code":
        if not row["repo_name"] or not row["path"]:
            return None
        key = f'{row["repo_name"]}/{row["path"]}'
        text = row["code"]
        extra.update(language=row["language"], repo=row["repo_name"], path=row["path"])
        name = str(row["license"]).lower()
        license_id = next((s for s in CODE_LICENSES if s.lower() == name), None)
    elif shard.domain == "chat":
        if len(row["sources"]) != 1:
            return None
        source, = row["sources"]
        key = row["conversation_id"]
        license_id = source["license"]
        if license_id not in CHAT_LICENSES:
            return None
        extra.update(date=source.get("conversation_date"), upstream=source["source_url"],
                     upstream_id=source["source_record_id"])
        text = transcript(row["messages"], template, False)
    else:
        key, license_id = row["session_id"], "CC-BY-4.0"
        text = transcript(row["messages"], template, True)
    if not key or not license_id or not text:
        return None
    text = text[:LONG_CHARS]
    if not text.strip():
        return None
    # A revision or a second copy of the same source must not buy another draw.
    return dict(id=f"{shard.dataset}:{key}", text=text, row_id=index,
                license=license_id, **shard._asdict(), **extra)


def recent(value):
    try:
        return date.fromisoformat(str(value)[:10]) > CUTOFF
    except ValueError:
        return False


def visible(domain, text):
    if domain == "prose":
        return not text.isascii()
    if domain == "chat":
        return text.count("<|im_start|>user") >= 2 and "<|im_start|>assistant" in text
    if domain == "tools":
        return "<|channel_start|>tools" in text
    return True


def sample_size(domain, per_stratum):
    # Prose and code each span two shards. TCA chats often share the first
    # 512 tokens, so keep extra rows from the same shard for distinct prompts.
    return (per_stratum + 24) * {"chat": 4, "tools": 2}.get(domain, 1)


def sample(shard, stream, template, tokenizer, overlap, seed, count, seen):
    """Bound memory independently of shard size. Reserve long candidates
    before sampling across both length bins, with date priority in each.
    """
    rng = random.Random(f"{seed}/{shard.dataset}/{shard.file}")
    bins = ([], [])
    for i, row in enumerate(stream):
        doc = document(shard, i, row, template)
        if not doc or len(doc["text"]) < 1500:
            continue
        pool = bins[len(doc["text"]) >= 90_000]
        item = (recent(doc.get("date")), rng.random(), i, doc)
        if len(pool) < 2 * count:
            heapq.heappush(pool, item)
        else:
            heapq.heappushpop(pool, item)

    # Reserve both extremes. A lengthy transcript can be useless at 255
    # tokens if its first answer delays the next user turn.
    short, long = (sorted(pool, reverse=True) for pool in bins)
    # In each domain the hold-out needs eight documents at 4k or above.
    # Keep headroom for the six draws in the pilot, plus prefix collisions.
    reserve = min(16, count)
    rest = sorted(short + long[reserve:], reverse=True)
    if shard.domain in ("chat", "tools"):
        def early(item):
            ids = tokenizer.encode(item[-1]["text"][:2048], add_special_tokens=False).ids
            return visible(shard.domain, tokenizer.decode(ids[:255], skip_special_tokens=False))

        # Stable partition within each date class. The builder makes the
        # authoritative check on the complete, re-tokenized excerpts.
        rest.sort(key=lambda item: (item[0], early(item)), reverse=True)
    selected = complete = 0
    for _, _, _, doc in long[:reserve] + rest:
        if selected >= count:
            break
        # Compare equal-length prefixes even across different excerpt lengths.
        prefix = doc["text"][:SHORT_CHARS]
        marks = {build.normalized(doc["id"]), build.normalized(prefix)}
        if complete >= reserve:
            doc["text"] = prefix
        text = doc["text"]
        if not visible(shard.domain, text) or not seen.isdisjoint(marks) or overlap.matches(text):
            continue
        if len(text) > SHORT_CHARS:
            complete += len(tokenizer.encode(text, add_special_tokens=False).ids) >= 32768
        seen.update(marks)
        selected += 1
        yield doc


def publish(root, documents, tokenizer, n, seed, excluded, used):
    dest = root / "sources.jsonl"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / dest.name
        with path.open("wb") as out:
            for doc in documents:
                out.write(encoded(doc) + b"\n")
        pools = build.records(path, tokenizer)
        for domain in DOMAINS:
            sizes = [len(ids) for ids, _ in pools[domain]]
            print(domain, len(sizes), "documents,", sum(x >= 32768 for x in sizes), ">=32k")
        # Each build reloads the same pools. select updates both exclusion
        # sets in place, including the pilot fingerprints.
        for size in (3, n):
            build.select({d: pool[:] for d, pool in pools.items()}, tokenizer, size,
                         seed, excluded, used)
        write_new(dest, path.read_bytes())
    print(dest, "sha256", sha(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dir", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-stratum", type=int, default=32)
    parser.add_argument("--max-mib", type=int, default=MAX_BYTES // 1024**2)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--v3", type=Path, default=MODEL.parent / "goldens/corpus-v3/greedy.json")
    args = parser.parse_args()
    require(0 < args.max_mib <= MAX_BYTES // 1024**2 and args.per_stratum >= 32,
            "use 1..2048 MiB and at least 32 per stratum")
    args.dir.mkdir(parents=True, exist_ok=True)
    require(not (args.dir / "sources.jsonl").exists(), "sources.jsonl already exists")
    # Set before importing any Hub clients. Avoid a second Xet cache outside DIR.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from tokenizers import Tokenizer

    tok = args.model / "tokenizer.json"
    require(sha(tok) == PINS[tok.name], "wrong tokenizer")
    tokenizer = Tokenizer.from_file(str(tok))
    template = load_template(args.model)
    v3 = args.v3 / "greedy.json" if args.v3.is_dir() else args.v3
    excluded, used, _ = build.exclusions(v3, [], tokenizer)
    overlap = Overlap(parse(v3.read_bytes())["cases"])

    def documents():
        seen = set()
        for shard, path in download(args.dir, args.max_mib * 1024**2):
            count = sample_size(shard.domain, args.per_stratum)
            yield from sample(shard, rows(path), template, tokenizer, overlap,
                              args.seed, count, seen)

    publish(args.dir, documents(), tokenizer, args.per_stratum, args.seed, excluded, used)


if __name__ == "__main__":
    main()
