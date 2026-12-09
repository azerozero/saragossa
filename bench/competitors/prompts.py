"""Fresh prompts for the competitor bench and the expected id fingerprints.

Run with the MLX venv (tokenizers, jinja2, transformers are already in it):

  models/mlxenv/bin/python -I bench/competitors/prompts.py build OUT_DIR
  models/mlxenv/bin/python -I bench/competitors/prompts.py expect OUT_DIR PLAN.json

`build` cuts the frozen public sources (rust-src of the pinned toolchain,
wikitext-2 raw train) to the exact target number of tokens, template and
nonce included, and writes `OUT_DIR/prompts.json` (texts, sha, lengths).
`expect` computes, for each (prompt, nonce) pair of the plan, the id
fingerprint through two independent paths: `tokenizers` + jinja2 rendering of
the checkpoint template, and `transformers.apply_chat_template` (the mlx-lm path).
"""

import hashlib
import json
import pathlib
import re
import sys
import unicodedata

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from config import path  # noqa: E402

CHECKPOINT = path("MLX_CKPT")
NVFP4 = path("NVFP4_CKPT")
RUST_SRC = path("RUST_SRC")
# wiki.train.raw extracted from wikitext-2-raw-v1.zip (single source:
# https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip).
WIKITEXT = path("WIKITEXT_TRAIN")
# Published sha256 of the sources: any drift stops the build.
WIKITEXT_ZIP_SHA256 = "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"
WIKITEXT_TRAIN_SHA256 = "6707892fa3788b5ab9ed78ab5ff37d9fe825f6011a2ad4fcd6a6d467f0e7da57"

# Nonce: 16 digits, one token per digit (\p{N} pre-tokenizer), so the prompt
# length does not depend on its value.
NONCE_PLACEHOLDER = "0" * 16
NONCE_LINE = "Request id: {nonce}\n\n"

CODE_INSTRUCTION = (
    "\n\nAbove is source code from the Rust standard library. Write a detailed "
    "technical review of it: explain the purpose of each main type and function, "
    "how they interact, and the invariants they rely on, then propose three "
    "concrete improvements with example code. Write at least 600 words."
)
PROSE_INSTRUCTION = (
    "\n\nAbove is an encyclopedia text. Write a detailed summary and analysis of "
    "it, section by section, then discuss what it leaves out and which sources a "
    "reader should consult next. Write at least 600 words."
)
LONG_CODE_INSTRUCTION = (
    "\n\nAbove are source files from the Rust standard library. Choose the five "
    "most important types defined in them and, for each one, explain in detail "
    "its purpose, its invariants and how the other files use it. Write at least "
    "600 words."
)

CHAT = {
    "chat-1": "Write a detailed tutorial on implementing a thread-safe LRU cache in "
              "Rust, with complete code and an explanation of every design choice.",
    "chat-2": "Explain how the TCP congestion control algorithms Reno, CUBIC and BBR "
              "differ. Give a thorough comparison with concrete examples and numbers.",
    "chat-3": "Write a Python script that parses web server access logs and reports "
              "hourly statistics per status code, then explain it line by line.",
    "chat-4": "Write a short story of at least 800 words about a lighthouse keeper "
              "who finds a message in a bottle.",
    "chat-5": "Write a detailed essay on the causes, main events and consequences of "
              "the French Revolution.",
    "chat-6": "Give a comprehensive guide to brewing coffee with a French press: "
              "beans, grind, water, timing, and the most common mistakes.",
    "chat-7": "Write a detailed tutorial on building a small SQL query engine in "
              "Python, from parsing to joins, with code and worked examples.",
    "chat-8": "Explain how a city can redesign its public transport network. "
              "Discuss frequency, transfers, accessibility and funding in at least 600 words.",
    "chat-9": "Write a story of at least 800 words about a botanist who discovers "
              "a garden growing inside an abandoned railway station.",
    "chat-10": "Explain plate tectonics in depth, tracing the evidence from ocean "
               "floors, earthquakes and fossils, with examples from several continents.",
    "chat-11": "Write a comprehensive guide to making sourdough bread, explaining "
               "fermentation, hydration, kneading, proofing and how to diagnose failures.",
    "chat-12": "Write a detailed essay on the history of printing and its effects "
               "on science, education and politics, with concrete historical examples.",
    "chat-13": "Explain how to implement a durable write-ahead log in Rust, with "
               "code, crash recovery examples and a discussion of filesystem guarantees.",
    "chat-14": "Write a detailed guide to designing a controlled scientific "
               "experiment, covering randomization, confounders and statistical interpretation.",
    "chat-15": "Write a story of at least 800 words about two siblings restoring "
               "an old radio and hearing a broadcast from their childhood.",
    "chat-16": "Explain how an orchestra prepares a symphony for performance, "
               "from score study to rehearsals, with detailed examples of musical decisions.",
    "chat-17": "Write a comprehensive guide to restoring a wetland ecosystem, "
               "covering hydrology, native species, monitoring and community involvement.",
    "chat-18": "Write a detailed essay comparing navigation by stars, marine "
               "chronometers and satellites, explaining the mathematics with worked examples.",
    "tune-chat-1": "Explain in depth how a garbage collector based on generational "
                   "copying works, with diagrams described in text and pseudo-code.",
    # EOS probes for validation: natural stop expected well before 400 tokens.
    "eos-short-1": "What is the capital of France? Answer with one word only.",
    "eos-short-2": "List the three primary colors of paint, separated by commas, and nothing else.",
}

# (id, split, target_tokens, source). Code sources: path relative to
# RUST_SRC. Prose sources: rank among the admissible articles.
DOCS = [
    ("code4k-1", "eval", 4096, ("rust", "alloc/src/collections/binary_heap/mod.rs")),
    ("code4k-2", "eval", 4096, ("rust", "core/src/str/pattern.rs")),
    ("code4k-3", "eval", 4096, ("rust", "std/src/io/stdio.rs")),
    ("code4k-4", "eval", 4096, ("rust", "alloc/src/collections/btree/map.rs")),
    ("code4k-5", "eval", 4096, ("rust", "alloc/src/collections/btree/set.rs")),
    ("code4k-6", "eval", 4096, ("rust", "alloc/src/string.rs")),
    ("code4k-7", "eval", 4096, ("rust", "alloc/src/sync.rs")),
    ("code4k-8", "eval", 4096, ("rust", "alloc/src/vec/mod.rs")),
    ("code4k-9", "eval", 4096, ("rust", "std/src/fs.rs")),
    ("prose4k-1", "eval", 4096, ("wiki", 0)),
    ("prose4k-2", "eval", 4096, ("wiki", 1)),
    ("prose4k-3", "eval", 4096, ("wiki", 2)),
    ("prose4k-4", "eval", 4096, ("wiki", 4)),
    ("prose4k-5", "eval", 4096, ("wiki", 5)),
    ("prose4k-6", "eval", 4096, ("wiki", 6)),
    ("prose4k-7", "eval", 4096, ("wiki", 7)),
    ("prose4k-8", "eval", 4096, ("wiki", 8)),
    ("prose4k-9", "eval", 4096, ("wiki", 9)),
    ("code32k-1", "eval", 32768, ("rust", "alloc/src/collections/vec_deque/mod.rs")),
    ("prose32k-1", "eval", 32768, ("wikicat", 10)),
    ("code256k-1", "eval", 261000, ("rustcat", "core/src")),
    ("tune-code4k-1", "tune", 4096, ("rust", "std/src/sync/mpsc.rs")),
    ("tune-prose4k-1", "tune", 4096, ("wiki", 3)),
    ("tune-code32k-1", "tune", 32768, ("rust", "alloc/src/rc.rs")),
]


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def is_4k(prompt_id):
    """4k evaluation documents, the only ones covered by TTFT repetitions."""
    return any(p == prompt_id and split == "eval" and target == 4096
               for p, split, target, _ in DOCS)


def fnv1a64(ids):
    """Same fingerprint as `prompt_fnv1a64` in the saragossa serve log."""
    value = 0xCBF29CE484222325
    for token in ids:
        for byte in int(token).to_bytes(4, "little"):
            value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def ids_sha256(ids):
    return sha256_bytes(b"".join(int(t).to_bytes(4, "little") for t in ids))


def has_combining_mark(text):
    """The checkpoint's two tokenizers diverge on \\p{M}: such texts are excluded."""
    return any(unicodedata.category(char).startswith("M") for char in text)


class Renderer:
    """Checkpoint jinja template + `tokenizers`, without transformers."""

    def __init__(self, checkpoint):
        import jinja2
        import tokenizers

        self.tokenizer = tokenizers.Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])

        def raise_exception(message):
            raise ValueError(message)

        env.globals["raise_exception"] = raise_exception
        self.template_text = (checkpoint / "chat_template.jinja").read_text()
        self.template = env.from_string(self.template_text)

    def render(self, content):
        return self.template.render(
            messages=[{"role": "user", "content": content}],
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def ids(self, content):
        return self.tokenizer.encode(self.render(content), add_special_tokens=False).ids

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def detokenize_wikitext(text):
    """Ordinary prose spacing: no space before closing punctuation nor after
    opening punctuation, no space around line breaks."""
    text = re.sub(r" ([,.;:!?)\]]|'s\b|'t\b|n't\b|'re\b|'ve\b|'m\b|'ll\b|'d\b)", r"\1", text)
    text = re.sub(r"([(\[]) ", r"\1", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n[ \t]+", "\n", text)


def wiki_articles():
    data = WIKITEXT.read_bytes()
    if sha256_bytes(data) != WIKITEXT_TRAIN_SHA256:
        raise SystemExit(f"{WIKITEXT}: unexpected sha256")
    text = data.decode("utf-8")
    # Article title: "= Title =" alone on its line (not "= = Section = =").
    parts = re.split(r"\n (= [^=\n][^\n]*? =) \n", text)
    articles = []
    for index in range(1, len(parts) - 1, 2):
        title = parts[index].strip("= ").strip()
        body = parts[index + 1]
        # Wikitext detokenization of numbers, then of spacing: the llmd tokenizer
        # split raw wikitext differently (prompt_tokens +7 to +102), unlike
        # ordinary prose (post-validation decision, protocol §15).
        body = body.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        body = detokenize_wikitext(body)
        articles.append((title, f"{title}\n{body.strip()}\n"))
    return articles


def admissible(articles, renderer, min_tokens):
    return [
        (title, body) for title, body in articles
        if not has_combining_mark(body)
        and unicodedata.normalize("NFC", body) == body
        and len(renderer.encode(body)) >= min_tokens
    ]


def rust_file(rel):
    path = RUST_SRC / rel
    data = path.read_bytes()
    return data.decode("utf-8"), {"path": rel, "sha256": sha256_bytes(data)}


def rust_concat(root, exclude, renderer, min_tokens):
    """Sorted .rs files under `root`, tests excluded, up to `min_tokens`."""
    pieces, files, total = [], [], 0
    for path in sorted((RUST_SRC / root).rglob("*.rs")):
        rel = str(path.relative_to(RUST_SRC))
        if rel in exclude or "/tests" in rel or rel.endswith("tests.rs"):
            continue
        data = path.read_bytes()
        text = f"// file: {rel}\n{data.decode('utf-8')}\n"
        if has_combining_mark(text):
            continue
        pieces.append(text)
        files.append({"path": rel, "sha256": sha256_bytes(data)})
        total += len(renderer.encode(text))
        if total >= min_tokens:
            break
    return "".join(pieces), files


def fit(renderer, doc, instruction, target):
    """Longest prefix of `doc` (in tokens) such that the full prompt fits in `target`.

    The rendered length is **at most** the target (published as is): the
    tokenization boundary may prevent reaching it exactly.
    """
    doc_ids = renderer.encode(doc)

    def content(n):
        text = renderer.decode(doc_ids[:n]).rstrip("�")
        return NONCE_LINE.format(nonce=NONCE_PLACEHOLDER) + text + instruction

    low, high = 0, len(doc_ids)
    while low < high:
        mid = (low + high + 1) // 2
        if len(renderer.ids(content(mid))) <= target:
            low = mid
        else:
            high = mid - 1
    best = content(low)
    return best, len(renderer.ids(best))


def build(out_dir):
    renderer = Renderer(CHECKPOINT)
    articles = wiki_articles()
    wiki4k = admissible(articles, renderer, 4600)
    used = {source[1] for _, _, _, source in DOCS if source[0] == "rust"}
    prompts = []
    for prompt_id, text in CHAT.items():
        content = NONCE_LINE.format(nonce=NONCE_PLACEHOLDER) + text
        prompts.append({
            "id": prompt_id, "kind": "chat", "split": ("tune" if prompt_id.startswith("tune") else "probe" if prompt_id.startswith("eos") else "eval"),
            "target_tokens": None, "content": content, "source": {"origin": "harness"},
        })
    for prompt_id, split, target, source in DOCS:
        kind = "code" if source[0].startswith("rust") else "prose"
        if source[0] == "rust":
            doc, meta = rust_file(source[1])
            meta = {"origin": "rust-src 1.98.1", "files": [meta]}
        elif source[0] == "rustcat":
            doc, files = rust_concat(source[1], used, renderer, target + 2000)
            meta = {"origin": "rust-src 1.98.1", "files": files}
        elif source[0] == "wiki":
            title, doc = wiki4k[source[1]]
            meta = {"origin": "wikitext-2-raw-v1 train", "articles": [title]}
        else:
            # Consecutive admissible articles, starting at the given rank.
            chosen, total = [], 0
            for title, body in wiki4k[source[1]:]:
                chosen.append((title, body))
                total += len(renderer.encode(body))
                if total >= target + 2000:
                    break
            doc = "\n".join(body for _, body in chosen)
            meta = {"origin": "wikitext-2-raw-v1 train", "articles": [t for t, _ in chosen]}
        if source[0] in ("wiki", "wikicat"):
            meta["zip_sha256"] = WIKITEXT_ZIP_SHA256
            meta["train_sha256"] = WIKITEXT_TRAIN_SHA256
        instruction = {"code": CODE_INSTRUCTION, "prose": PROSE_INSTRUCTION}[kind]
        if source[0] == "rustcat":
            instruction = LONG_CODE_INSTRUCTION
        if source[0] == "rust" and len(renderer.encode(doc)) < target:
            raise SystemExit(f"{prompt_id}: source too short for {target} tokens")
        content, actual = fit(renderer, doc, instruction, target)
        prompts.append({
            "id": prompt_id, "kind": kind, "split": split, "target_tokens": target,
            "content": content, "source": meta,
        })
    for prompt in prompts:
        # The checkpoint's jinja rendering must equal saragossa's native ChatML
        # (`render_qwen_chatml`, thinking disabled) byte for byte.
        chatml = (f"<|im_start|>user\n{prompt['content']}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        if renderer.render(prompt["content"]) != chatml:
            raise SystemExit(f"{prompt['id']}: jinja rendering differs from saragossa ChatML")
        ids = renderer.ids(prompt["content"])
        prompt["prompt_tokens"] = len(ids)
        prompt["content_sha256"] = sha256_bytes(prompt["content"].encode("utf-8"))
        prompt["ids_sha256_placeholder"] = ids_sha256(ids)
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "checkpoint": str(CHECKPOINT),
        "tokenizer_sha256": sha256_bytes((CHECKPOINT / "tokenizer.json").read_bytes()),
        "chat_template_sha256": sha256_bytes(renderer.template_text.encode("utf-8")),
        "nonce_line": NONCE_LINE,
        "prompts": prompts,
    }
    (out / "prompts.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    for prompt in prompts:
        print(f"{prompt['id']:16} {prompt['split']:5} {prompt['prompt_tokens']:7} {prompt['content_sha256'][:12]}")


def with_nonce(content, nonce):
    placeholder = NONCE_LINE.format(nonce=NONCE_PLACEHOLDER)
    if not content.startswith(placeholder) or len(nonce) != 16 or not nonce.isdigit():
        raise ValueError("invalid nonce or content without a nonce line")
    return NONCE_LINE.format(nonce=nonce) + content[len(placeholder):]


def expect(out_dir, plan_path):
    """Expected fingerprints of each (prompt, nonce) pair of the plan."""
    from transformers import AutoTokenizer

    out = pathlib.Path(out_dir)
    prompts = {p["id"]: p for p in json.loads((out / "prompts.json").read_text())["prompts"]}
    plan = json.loads(pathlib.Path(plan_path).read_text())
    renderer = Renderer(CHECKPOINT)
    llmd_renderer = Renderer(NVFP4)
    hf = AutoTokenizer.from_pretrained(str(CHECKPOINT))
    # Successive plans of the same run complete the same file.
    path = out / "expected.json"
    expected = json.loads(path.read_text()) if path.exists() else {}
    pairs = sorted({(r["prompt"], r["nonce"]) for r in plan["requests"]})
    for prompt_id, nonce in pairs:
        content = with_nonce(prompts[prompt_id]["content"], nonce)
        ids = renderer.ids(content)
        hf_ids = list(hf.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True,
            tokenize=True, enable_thinking=False, return_dict=False,
        ))
        llmd_ids = llmd_renderer.ids(content)
        expected[f"{prompt_id}|{nonce}"] = {
            "prompt_tokens": len(ids),
            "fnv1a64": fnv1a64(ids),
            "ids_sha256": ids_sha256(ids),
            "transformers_fnv1a64": fnv1a64(hf_ids),
            "llmd_offline_fnv1a64": fnv1a64(llmd_ids),
            "content_sha256": sha256_bytes(content.encode("utf-8")),
        }
        if len(ids) != prompts[prompt_id]["prompt_tokens"]:
            raise SystemExit(f"{prompt_id}: length depends on the nonce")
    (out / "expected.json").write_text(json.dumps(expected, indent=1))
    disagree = sorted(key for key, e in expected.items()
                      if not e["fnv1a64"] == e["transformers_fnv1a64"] == e["llmd_offline_fnv1a64"])
    print(f"{len(expected)} pairs, {len(expected) - len(disagree)} identical across the three paths")
    # Blocking: a disagreement between tokenizers forbids the campaign on these prompts.
    if disagree:
        raise SystemExit(f"ids differ across tokenizers: {disagree[:5]}")


def _self_check():
    # Wiki ranks come from the same admissible list. Reserving the whole run
    # of wikicat avoids an overlap whatever its length.
    wiki = [source[1] for _, _, _, source in DOCS if source[0] == "wiki"]
    starts = [source[1] for _, _, _, source in DOCS if source[0] == "wikicat"]
    assert len(wiki) == len(set(wiki)) and all(rank < min(starts) for rank in wiki)
    rust = [source[1] for _, _, _, source in DOCS if source[0] == "rust"]
    assert len(rust) == len(set(rust))
    roots = [source[1] for _, _, _, source in DOCS if source[0] == "rustcat"]
    for p, _, _, source in DOCS:
        if p in {f"code4k-{i}" for i in range(4, 10)}:
            assert all(not source[1].startswith(root + "/") for root in roots)
    assert all(is_4k(f"{kind}4k-{i}") for kind in ("code", "prose") for i in range(1, 10))
    assert not is_4k("tune-code4k-1") and not is_4k("code32k-1")
    # Vector shared with the Rust test `prompt_fingerprint_matches_reference_fnv1a`.
    assert fnv1a64([]) == "cbf29ce484222325"
    assert fnv1a64([248045, 872, 198]) == "a5c9734054dc81d8"
    assert with_nonce(NONCE_LINE.format(nonce=NONCE_PLACEHOLDER) + "x", "1" * 16).startswith(
        "Request id: 1111111111111111\n\nx")
    assert has_combining_mark("é") and not has_combining_mark("é")
    assert detokenize_wikitext("Rock 's first ( 1840 ) , then .\n = = B = = \n") == (
        "Rock's first (1840), then.\n= = B = =\n")


if __name__ == "__main__":
    _self_check()
    if len(sys.argv) >= 3 and sys.argv[1] == "build":
        build(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "expect":
        expect(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 1:
        print("prompts: self-test ok")
    else:
        raise SystemExit(__doc__)
