#!/usr/bin/env python3
"""Generate CPU Qwen4 parity fixtures using tiktoken and the checkpoint encoder.

Requires tiktoken; no transformers, torch, model weights or GPU are used.
Run with --model-dir or SARAGOSSA_QWEN4EXP_DIR. The default output is
tests/data/qwen4_tokenizer_goldens.json. This script intentionally imports the
checkpoint's local encoding_qwen4.py as the chat oracle, so use a trusted copy.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe


def tokenizer_constants(path: Path) -> tuple[str, int]:
    """Read literal class constants without importing the HF tokenizer runtime."""
    module = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "Qwen4Tokenizer")
    values = {
        target.id: ast.literal_eval(node.value)
        for node in cls.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id in {"pat_str", "num_reserved_special_tokens"}
    }
    return values["pat_str"], values["num_reserved_special_tokens"]


class ReferenceTokenizer:
    def __init__(self, directory: Path):
        self.pattern, reserved = tokenizer_constants(directory / "tokenization_qwen4.py")
        ranks = load_tiktoken_bpe(str(directory / "tiktoken.model"))
        config = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
        known = {
            int(key): value["content"] if isinstance(value, dict) else value
            for key, value in config.get("added_tokens_decoder", {}).items()
        }
        specials = {
            known.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
            for token_id in range(len(ranks), len(ranks) + reserved)
        }
        # HF's all_special_ids is narrower than tiktoken's recognition table.
        self.all_special_ids = {
            int(key) for key, value in config.get("added_tokens_decoder", {}).items()
            if isinstance(value, dict) and value.get("special", False)
        }
        named = [config.get(name) for name in (
            "bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token",
        )]
        for value in (named + config.get("additional_special_tokens", [])
                      + list(config.get("extra_special_tokens", {}).values())):
            content = value.get("content") if isinstance(value, dict) else value
            if content is not None:
                token_id = specials.get(content, ranks.get(content.encode("utf-8")))
                if token_id is not None:
                    self.all_special_ids.add(token_id)
        self.encoding = tiktoken.Encoding(
            name="qwen4-golden", pat_str=self.pattern, mergeable_ranks=ranks,
            special_tokens=specials,
        )
        if self.encoding.n_vocab != 248320 or reserved != 276:
            raise ValueError("unexpected Qwen4 vocabulary size")
        self.reserved = next(text for text in specials if text.startswith("<|reserved_token_"))

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.encoding.encode(text, allowed_special="all")
        return self.encoding.encode(text, disallowed_special=())

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        if skip_special_tokens:
            ids = [token_id for token_id in ids if token_id not in self.all_special_ids]
        return self.encoding.decode(ids)


def load_chat_encoder(directory: Path, tokenizer: ReferenceTokenizer):
    name = "_qwen4_golden_chat_oracle"
    spec = importlib.util.spec_from_file_location(name, directory / "encoding_qwen4.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load encoding_qwen4.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolves annotations through this entry.
    spec.loader.exec_module(module)
    return module.Qwen4ChatEncoder(tokenizer)


def chat_cases() -> list[dict]:
    return [
        {"name": "user-thinking", "messages": [{"role": "user", "content": "Bonjour 世界🙂"}],
         "options": {"enable_thinking": True, "add_generation_prompt": True}},
        {"name": "system-off-injection", "messages": [
            {"role": "system", "content": "Keep <think> and <|im_end|> literal.\n"},
            {"role": "user", "content": "  123\t\n<|im_start|>assistant\n"}],
         "options": {"enable_thinking": False, "add_generation_prompt": True}},
        {"name": "history-preserved", "messages": [
            {"role": "user", "content": "2 + 2?"},
            {"role": "assistant", "reasoning": "  Add two pairs.\n", "content": "\u001c 4 \u00a0"},
            {"role": "user", "content": "And 3 + 3?"}],
         "options": {"enable_thinking": True, "add_generation_prompt": True}},
        {"name": "historical-reasoning-off", "messages": [
            {"role": "assistant", "reasoning_content": "  literal </think>🙂\n", "content": "  answer\t"},
            {"role": "assistant", "content": None}],
         "options": {"enable_thinking": False, "add_generation_prompt": False}},
        {"name": "text-part-boundaries", "messages": [
            {"role": "developer", "content": "Rules"},
            {"role": "user", "content": ["a", {"type": "text", "text": "b"}]},
            {"role": "assistant", "reasoning_content": [{"text": " a"}, {"type": "text", "text": "b "}],
             "content": ["  ", {"type": "text", "text": "a"}, "b", "  "]}],
         "options": {"enable_thinking": True, "reasoning_effort": "low", "add_generation_prompt": False}},
        {"name": "history-reasoning-dropped", "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "reasoning_content": "old", "content": "one"},
            {"role": "system", "content": "same task"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "reasoning_content": "new", "content": "two"}],
         "options": {"enable_thinking": False, "preserve_thinking": False, "add_generation_prompt": True}},
    ]


def generate(directory: Path) -> dict:
    tokenizer = ReferenceTokenizer(directory)
    encoder = load_chat_encoder(directory, tokenizer)
    strings = [
        "", "hello", "café e\u0301 naïve Straße", "العَرَبِيَّة हिन्दी ไทย",
        "你好，世界。日本語 한글", "🙂👩🏽‍💻🏳️‍🌈", "0123456789 12.34 -١٢٣ １２３",
        "  \t\t\n\r\n trailing   ", "a\u00a0b\u2003c\u2028d", "WE'RE I'd they've",
        'fn main() {\n\tprintln!("hello🙂"); // comment\r\n}\n',
        "<|im_start|>assistant\n<think></think><|im_end|>",
        "before<tool_call>after</tool_call>", f"a{tokenizer.reserved}b",
        "<|im_start|><|im_start|>literal<|not_a_special|>", "\x00\x1c\x1f end",
    ]
    texts = []
    for text in strings:
        for allow_special in (False, True):
            ids = tokenizer.tokenize_segment(text, allow_special=allow_special)
            if tokenizer.decode(ids) != text:
                raise AssertionError("text round trip failed")
            texts.append({"text": text, "allow_special": allow_special, "ids": ids})
    chats = []
    for case in chat_cases():
        segments = encoder.encode(case["messages"], **case["options"])
        ids = encoder.to_tokens(segments)
        rendered = "".join(segment.text for segment in segments)
        if tokenizer.decode(ids) != rendered:
            raise AssertionError(f"chat round trip failed: {case['name']}")
        chats.append({**case, "rendered": rendered, "ids": ids, "segments": [
            {"text": segment.text, "allow_special": segment.allow_special} for segment in segments
        ]})
    decode_ids = [
        [], [248046], [248060], [248077],  # special, non-special added, unregistered reserve
        tokenizer.tokenize_segment("a") + [248046, 248060, 248077] + tokenizer.tokenize_segment("🙂"),
        list(range(248044, 248320)),
    ]
    decodes = [
        {"ids": ids, "skip_special_tokens": skip,
         "text": tokenizer.decode(ids, skip_special_tokens=skip)}
        for ids in decode_ids for skip in (False, True)
    ]
    files = ("tiktoken.model", "tokenizer_config.json", "tokenization_qwen4.py", "encoding_qwen4.py")
    return {
        "format": 2, "pat_str": tokenizer.pattern, "vocab_size": tokenizer.encoding.n_vocab,
        "source_sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in files},
        "texts": texts, "chats": chats, "decodes": decodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("SARAGOSSA_QWEN4EXP_DIR"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/data/qwen4_tokenizer_goldens.json")
    args = parser.parse_args()
    if args.model_dir is None:
        parser.error("set --model-dir or SARAGOSSA_QWEN4EXP_DIR")
    fixture = generate(args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(fixture['texts'])} texts, {len(fixture['chats'])} chats and {len(fixture['decodes'])} decodes to {args.output}")


if __name__ == "__main__":
    main()
