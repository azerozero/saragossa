"""Oracle MLX glouton pour Qwen4-35B-A3B (format MLX affine, tronc texte).

Usage : python -I qwen4_mlx_greedy.py MODEL_DIR IDS_FILE N [--top 5]

IDS_FILE contient les identifiants du prompt séparés par des virgules. Le
script prefill le prompt, puis choisit l'argmax à chaque pas pendant N pas,
y compris après EOS, et écrit un JSON : versions, ids générés, et pour chaque
pas le top-k (ids, logits) pour mesurer les marges en cas de divergence.
"""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx_vlm.utils import load_model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("ids_file", type=Path)
    parser.add_argument("count", type=int)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    if args.count < 1 or args.top < 1:
        parser.error("count et --top doivent être >= 1")

    prompt = [int(t) for t in args.ids_file.read_text().split(",") if t.strip()]
    if not prompt:
        parser.error("prompt vide")
    model = load_model(args.model_dir, trust_remote_code=False)
    lm = model.language_model
    cache = lm.make_cache()

    def logits_of(ids):
        out = lm(mx.array([ids]), cache=cache)
        last = out.logits[0, -1].astype(mx.float32)
        mx.eval(last)
        return last

    logits = logits_of(prompt)
    generated, steps = [], []
    for step in range(args.count):
        order = mx.argsort(-logits)[: args.top]
        top_ids = order.tolist()
        steps.append({"ids": top_ids, "logits": logits[order].tolist()})
        token = mx.argmax(logits).item()
        generated.append(token)
        if step + 1 < args.count:
            logits = logits_of([token])

    json.dump(
        {
            "mlx": version("mlx"),
            "mlx_vlm": version("mlx-vlm"),
            "prompt_len": len(prompt),
            "tokens": generated,
            "steps": steps,
        },
        sys.stdout,
    )
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
