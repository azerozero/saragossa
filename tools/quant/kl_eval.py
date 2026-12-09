#!/usr/bin/env python3
"""KL divergence and top-1 agreement of a quantized model against its bf16 reference.

Measures, with teacher forcing, how far the output distribution of the
quantized model drifts from that of the bf16 model:

    KL(bf16 ‖ quant) averaged over the positions of each prompt
    top-1 agreement: fraction of positions where the argmax matches

Teacher forcing (a single forward on the prompt, no generation) makes the
measurement deterministic and independent of the sampling strategy.

The two models are loaded one after the other, never at the same time: a 27B
bf16 already weighs ~52 GB, and holding both would saturate unified memory.

Example
-------
    python kl_eval.py --reference MODEL-bf16 --candidate MODEL-quantized

Interpretation guide: KL < 0.05 excellent, < 0.15 good, > 0.3 noticeable
degradation; a top-1 agreement > 0.95 is close to lossless.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

# Short prompts covering prose, code and numerical reasoning. The set is frozen
# in the file so that two runs remain comparable: changing the
# prompts changes the KL values, not just their noise.
DEFAULT_PROMPTS = [
    "Explique en détail pourquoi le ciel est bleu et comment fonctionne la diffusion de Rayleigh.",
    "Résume les causes principales de la Révolution française de 1789.",
    "def fibonacci(n):\n    # renvoie le n-ieme terme\n    if n < 2:\n        return n\n    a, b = 0, 1\n",
    "Un train part de Paris à 14h00 à 120 km/h vers Lyon (450 km). À quelle heure arrive-t-il ?",
    "Écris une fonction Python qui vérifie si une chaîne est un palindrome, en ignorant la casse.",
]


def logits_for(model_path: Path, prompts: list[str]):
    """Teacher-forced forward on each prompt, then frees the model.

    The explicit `del` is necessary: without it, the second load
    adds to the first in unified memory instead of replacing it.
    """
    model, tokenizer = load(str(model_path))
    outputs = []
    for prompt in prompts:
        ids = mx.array(tokenizer.encode(prompt))[None]
        logits = model(ids)[0]  # [T, V]
        mx.eval(logits)
        outputs.append(logits)
    del model
    mx.clear_cache()
    return outputs


def kl_and_agreement(reference_logits, candidate_logits) -> tuple[float, float]:
    """Mean KL(reference ‖ candidate) and top-1 agreement over the positions."""
    reference = mx.softmax(reference_logits.astype(mx.float32), axis=-1)
    log_reference = mx.log(reference + 1e-9)
    log_candidate = mx.log(
        mx.softmax(candidate_logits.astype(mx.float32), axis=-1) + 1e-9
    )
    divergence = (reference * (log_reference - log_candidate)).sum(axis=-1)
    agreement = (
        reference_logits.argmax(-1) == candidate_logits.argmax(-1)
    ).astype(mx.float32)
    return divergence.mean().item(), agreement.mean().item()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KL and top-1 agreement of a quantized model against its bf16 reference.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--reference", required=True, type=Path, help="reference model (bf16)"
    )
    parser.add_argument(
        "--candidate", required=True, type=Path, help="quantized model to evaluate"
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        help="optional text file, one prompt per line, replacing the default set",
    )
    return parser.parse_args(argv)


def load_prompts(path: Path | None) -> list[str]:
    if path is None:
        return DEFAULT_PROMPTS
    if not path.is_file():
        raise SystemExit(f"prompt file not found: {path}")
    prompts = [line for line in path.read_text().splitlines() if line.strip()]
    if not prompts:
        raise SystemExit(f"no usable prompt in {path}")
    return prompts


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for label, path in (("reference", args.reference), ("candidate", args.candidate)):
        if not path.is_dir():
            raise SystemExit(f"{label} model not found: {path}")

    prompts = load_prompts(args.prompts)

    print(f"[1/2] reference forward {args.reference}...", flush=True)
    reference_logits = logits_for(args.reference, prompts)
    print(f"[2/2] candidate forward {args.candidate}...", flush=True)
    candidate_logits = logits_for(args.candidate, prompts)

    divergences, agreements = [], []
    for index in range(len(prompts)):
        divergence, agreement = kl_and_agreement(
            reference_logits[index], candidate_logits[index]
        )
        divergences.append(divergence)
        agreements.append(agreement)
        print(
            f"prompt {index}: KL={divergence:.4f}  top1_agreement={agreement:.3f}",
            flush=True,
        )

    mean_divergence = sum(divergences) / len(divergences)
    mean_agreement = sum(agreements) / len(agreements)
    print(f"\nmean: KL={mean_divergence:.4f}  top1_agreement={mean_agreement:.3f}")
    print(
        "guide: KL < 0.05 excellent, < 0.15 good, > 0.3 degraded; "
        "top1_agreement > 0.95 close to lossless"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
