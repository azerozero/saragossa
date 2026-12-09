"""Copy `tokenizer.json` unchanged from the source model.

transformers 5.x (before 5.18) loads Qwen3.5 through `Qwen2Tokenizer`, which
forces its `\\p{L}+` regex; a `save_pretrained` then rewrites the file with
that regex and breaks scripts with combining marks (Devanagari, vocalized
Arabic, Thai). A quantization tool must therefore never let
transformers produce the output `tokenizer.json`. Stdlib only.
"""

import json
import pathlib
import shutil

NAME = "tokenizer.json"


def pretokenizer_regexes(path):
    """Pre-tokenizer regexes, in file order."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            pattern = node.get("pattern")
            if isinstance(pattern, dict) and isinstance(pattern.get("Regex"), str):
                found.append(pattern["Regex"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.loads(pathlib.Path(path).read_text(encoding="utf-8")).get("pre_tokenizer"))
    return found


def check_tokenizer(source, destination):
    """Fail if the output `tokenizer.json` differs from the source one."""
    src, dst = pathlib.Path(source) / NAME, pathlib.Path(destination) / NAME
    if not src.is_file():
        raise SystemExit(f"{NAME} absent de la source : {src}")
    if not dst.is_file():
        raise SystemExit(f"{NAME} absent de la sortie : {dst}")
    expected, actual = pretokenizer_regexes(src), pretokenizer_regexes(dst)
    if actual != expected:
        raise SystemExit(
            f"{dst} : regex du pré-tokenizer réécrite ({actual!r}) au lieu de celle "
            f"de {src} ({expected!r}) ; transformers l'a sans doute sauvegardé")
    if src.read_bytes() != dst.read_bytes():
        raise SystemExit(f"{dst} diffère octet à octet de {src}")


def copy_tokenizer(source, destination):
    """Copy the source `tokenizer.json` unchanged, then verify it."""
    shutil.copyfile(pathlib.Path(source) / NAME, pathlib.Path(destination) / NAME)
    check_tokenizer(source, destination)
