"""CPU-only tokenizer files for the campaign's single-turn Qwen4 requests."""

import base64
import json
from pathlib import Path

# src/qwen4_tokenizer/chat.rs, enable_thinking=false. mlx-vlm can pass text
# parts, while transformers and llama.cpp can pass a string.
TEMPLATE = """<|im_start|>system
Reasoning effort is set to off.<|im_end|>
<|im_start|>user
{% set content = messages[0]['content'] %}{{ content if content is string else content[0]['text'] }}<|im_end|>
{% if add_generation_prompt %}<|im_start|>assistant
<think></think>{% endif %}"""


def prepare(source, view):
    """Expose the same shards to mlx-vlm with a fast tokenizer and a Jinja template.

    The oQ4e export only ships tiktoken ranks and a Python chat encoder. Do
    not execute checkpoint code or write to the original model directory.
    """
    from tokenizers import AddedToken
    from transformers.convert_slow_tokenizer import TikTokenConverter

    class LocalConverter(TikTokenConverter):
        @staticmethod
        def load_tiktoken_bpe(path):
            with Path(path).open("rb") as handle:
                return {base64.b64decode(key): int(rank) for key, rank in
                        (line.split() for line in handle if line.strip())}

    config = json.loads((source / "tokenizer_config.json").read_text())
    added = config["added_tokens_decoder"]
    tokenizer = LocalConverter(vocab_file=source / "tiktoken.model",
                               pattern=config["pretokenize_regex"]).converted()
    # Match the reserved slots of the Rust tokenizer as well as named tokens.
    size = json.loads((source / "config.json").read_text())["text_config"]["vocab_size"]
    for key in range(tokenizer.get_vocab_size(), size):
        token = (AddedToken(**added[str(key)]) if str(key) in added
                 else AddedToken(f"<|reserved_token_{key}|>", special=True, normalized=False))
        tokenizer.add_tokens([token])
        if tokenizer.token_to_id(token.content) != key:
            raise ValueError(f"Qwen4 tokenizer id mismatch for {token.content}")
    config.pop("auto_map", None)
    config["tokenizer_class"] = "TokenizersBackend"
    if view.is_symlink() or view.resolve() == source.resolve():
        raise ValueError(f"expected a run-local directory: {view}")
    view.mkdir(exist_ok=True)
    generated = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    if any((view / name).is_symlink() for name in generated):
        raise ValueError(f"refusing to overwrite tokenizer symlinks in {view}")
    for path in source.iterdir():
        if path.suffix not in (".safetensors", ".json") or path.name in generated:
            continue
        link = view / path.name
        if not link.is_symlink():
            link.symlink_to(path.resolve())
        if link.resolve() != path.resolve():
            raise ValueError(f"{view} belongs to another checkpoint")
    tokenizer.save(str(view / "tokenizer.json"))
    (view / "tokenizer_config.json").write_text(json.dumps(config))
    (view / "chat_template.jinja").write_text(TEMPLATE)
