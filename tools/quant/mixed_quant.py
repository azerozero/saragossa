#!/usr/bin/env python3
r"""Sensitivity-based mixed quantization in the MLX affine format.

--target-bpw and --imatrix enable the calibrated 3/4/5/6/8 allocation (sensitivity.py),
with scales/biases and pinned modules counted in the budget. Without these options,
the historical recipe below stays independent of any corpus.

Allocates two bit widths per layer according to the quantization error
measured in weight space, then writes an MLX model loadable by `mlx-lm`
and by `saragossa`.

Method
------
For each linear layer, we measure the relative error of the low width:

    rel_err(W) = ‖W − dequant(quant(W))‖_F / ‖W‖_F

Layers are ranked by decreasing error and receive the high width until a
parameter budget is used up; the others keep the low width. It is
calibration-free: no dataset is involved, which makes the result
deterministic and reproducible.

On hybrid GatedDeltaNet/SSM architectures, this weight-space ranking beats
the activation-weighted ranking (imatrix style): the recurrent gate
projections are systematically under-protected by input-activation
proxies. Measured: KL 0.065 versus 0.18 to 0.20 for three imatrix
variants at equal bpw.

Two structural safeguards
-------------------------
`--force-high` pins to the high width, outside the budget, whatever
propagates its error. The default depends on the architecture: for dense
models only `embed` and `lm_head` are pinned, while `--moe` adds the SSM
recurrence, the router, the shared experts and full attention. Applying the
MoE recipe to a dense model would pin more than half of the parameters and
silently raise the bpw.

`--moe` decides **per layer trio** (gate/up/down together): the fused
expert kernels require identical widths, otherwise a mismatched layer
loses every fast path. Measured: 10 mismatched layers out of 40 dropped
decoding from 140+ to 95 tok/s.

Examples
--------
    # Dense 27B, mixed 3/4 bits, 30% of parameters in 4 bits
    python mixed_quant.py --input MODEL-bf16 --output OUTPUT \
        --low-bits 3 --high-bits 4 --high-fraction 0.30

    # MoE 35B-A3B: per-trio decision + structural safeguards
    python mixed_quant.py --input MODEL-bf16 --output OUTPUT \
        --low-bits 3 --high-bits 4 --high-fraction 0.22 --moe

    # Explore a more aggressive 2/3-bit mix
    python mixed_quant.py --input MODEL-bf16 --output OUTPUT \
        --low-bits 2 --high-bits 3 --high-fraction 0.35
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizer_sidecar import check_tokenizer  # noqa: E402

# Sidecar files copied as is from the source model (tokenizer, chat
# template, etc.). `config.json` is rewritten by quantization and the shard
# indexes are worthless once the weights are rewritten.
SIDECAR_SUFFIXES = (".json", ".jinja", ".txt", ".model")

# Minimal pinning, valid for a dense model: only the embedding tables and
# the output head are taken out of the budget. Pinning more would inflate
# the bpw with no signal.
DENSE_FORCE_HIGH = r"embed|lm_head"

# Pinning for hybrid SSM/MoE architectures: everything whose error
# propagates through the recurrence or the routing stays at the high width.
# Applying this to a dense model would pin all of attention, i.e. more than
# half of the parameters (measured 55.7% on a 0.6B, 4.35 bpw instead of 3.85).
MOE_FORCE_HIGH = (
    r"embed|lm_head|linear_attn|shared_expert|self_attn|\.mlp\.gate$"
)


def relative_quant_error(weight, bits: int, group_size: int) -> float:
    """Relative quantization error in Frobenius norm.

    The epsilon in the denominator avoids a division by zero on a layer of
    zero weights, a degenerate case that is possible on a pruned model.
    """
    import mlx.core as mx
    quantized, scales, biases = mx.quantize(weight, group_size=group_size, bits=bits)
    restored = mx.dequantize(
        quantized, scales, biases, group_size=group_size, bits=bits
    )
    error = mx.linalg.norm((weight - restored).astype(mx.float32))
    magnitude = mx.linalg.norm(weight.astype(mx.float32))
    return float(error / (magnitude + 1e-9))


def scan_layers(model, force_high: re.Pattern | None, bits: int, group_size: int):
    """Split the layers pinned to the high width from the tradeable ones.

    3D weights are MoE expert stacks (`SwitchLinear`); they count as
    candidates just like the 2D ones.
    """
    import mlx.core as mx
    forced: dict[str, int] = {}
    candidates: dict[str, tuple[float, int]] = {}

    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if weight is None or not hasattr(weight, "ndim") or weight.ndim not in (2, 3):
            continue
        if force_high is not None and force_high.search(name):
            forced[name] = int(weight.size)
            continue
        candidates[name] = (
            relative_quant_error(weight, bits, group_size),
            int(weight.size),
        )
        # Without this flush, scanning a 35B accumulates dequantize buffers
        # and saturates unified memory before the end.
        mx.clear_cache()

    return forced, candidates


def rank_candidates(candidates: dict[str, tuple[float, int]], group_trios: bool):
    """Rank the decision units by decreasing error.

    In `group_trios` mode, the unit is the whole layer (gate/up/down), whose
    error is the average weighted by parameter count.
    """
    if not group_trios:
        return [
            (error, size, [name])
            for name, (error, size) in sorted(
                candidates.items(), key=lambda kv: kv[1][0], reverse=True
            )
        ]

    trios: dict[str, list[tuple[str, float, int]]] = collections.defaultdict(list)
    for name, (error, size) in candidates.items():
        trios[name.rsplit(".", 1)[0]].append((name, error, size))

    ranked = []
    for members in trios.values():
        size = sum(n for _, _, n in members)
        weighted = sum(error * n for _, error, n in members) / max(size, 1)
        ranked.append((weighted, size, [name for name, _, _ in members]))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def allocate_bits(forced, ranked, total_params, high_fraction, low_bits, high_bits):
    """Allocate the high width in order of sensitivity until the budget runs out."""
    assignment = {name: high_bits for name in forced}
    budget = high_fraction * total_params
    used = 0

    for _, size, names in ranked:
        bits = high_bits if used + size <= budget else low_bits
        for name in names:
            assignment[name] = bits
        if bits == high_bits:
            used += size

    return assignment, used


def copy_sidecars(source: Path, destination: Path) -> None:
    for path in glob.glob(str(source / "*")):
        name = Path(path).name
        if not name.endswith(SIDECAR_SUFFIXES):
            continue
        if name == "config.json" or "index" in name:
            continue
        shutil.copy(path, destination)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sensitivity-based mixed quantization (MLX affine).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", required=True, type=Path, help="bf16 source model (directory)"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="directory of the quantized model"
    )
    parser.add_argument("--low-bits", type=int, default=None, help="low width (default 3; --base-bits with --target-bpw)")
    parser.add_argument("--base-bits", type=int, choices=(3, 4, 5, 6, 8), default=4,
                        help="starting width with --target-bpw (default 4)")
    parser.add_argument("--high-bits", type=int, default=None, help="high width (default 4; 6 with --target-bpw)")
    parser.add_argument("--target-bpw", type=float, help="actual language budget, 3/4/5/6/8 gs64 allocation")
    parser.add_argument("--imatrix", type=Path,
                        help="E[x²] per column; without it, --target-bpw ranks in weight space")
    parser.add_argument("--imatrix-blend", action="store_true",
                        help="weight E[x²] by sqrt(row_mean(W²) + W_ij²) during the fit")
    parser.add_argument(
        "--high-fraction",
        type=float,
        default=0.30,
        help="share of parameters promoted to the high width (0.0 to 1.0)",
    )
    parser.add_argument(
        "--group-size", type=int, default=64, help="MLX affine group size"
    )
    parser.add_argument(
        "--moe",
        action="store_true",
        help="decide per gate/up/down trio (required for the fused expert kernels)",
    )
    parser.add_argument(
        "--force-high",
        default=None,
        help="regex of modules pinned to the high width, outside the high-fraction budget "
        "but included in target-bpw. "
        "Default: minimal for dense (embed|lm_head), structural with --moe "
        "(recurrence, router, shared experts, attention). "
        "Empty string to disable.",
    )
    args = parser.parse_args(argv)
    if args.low_bits is None:
        args.low_bits = args.base_bits if args.target_bpw is not None else 3
    if args.high_bits is None:
        args.high_bits = 6 if args.target_bpw is not None else 4
    if args.force_high is None:
        # The right pinning depends on the architecture: applying the MoE recipe
        # to a dense model would pin all of attention and silently raise the
        # bpw. So we derive it from the mode instead of leaving it to chance.
        args.force_high = MOE_FORCE_HIGH if args.moe else DENSE_FORCE_HIGH
    return args


def validate(args: argparse.Namespace) -> None:
    """Reject invalid inputs before loading tens of GB."""
    if not args.input.is_dir():
        raise SystemExit(f"source model not found: {args.input}")
    if not (args.input / "config.json").is_file():
        raise SystemExit(f"config.json missing from {args.input}")
    if args.output.exists() or args.output.is_symlink():
        raise SystemExit(f"existing destination refused: {args.output}")
    if args.target_bpw is not None:
        import math
        if (not math.isfinite(args.target_bpw) or args.target_bpw <= 0
                or args.low_bits != args.base_bits or args.high_bits not in (5, 6, 8)
                or args.base_bits > args.high_bits or args.group_size != 64):
            raise SystemExit("--target-bpw must be positive and finite, --low-bits equal to --base-bits, "
                             "--base-bits <= --high-bits 5/6/8 and --group-size 64")
        if args.imatrix is not None and not args.imatrix.is_file():
            raise SystemExit(f"imatrix not found: {args.imatrix}")
        if args.imatrix_blend and args.imatrix is None:
            raise SystemExit("--imatrix-blend requires --imatrix")
    elif args.imatrix is not None or args.imatrix_blend:
        raise SystemExit("--imatrix and --imatrix-blend require --target-bpw")
    elif args.base_bits != 4:
        raise SystemExit("--base-bits requires --target-bpw")
    if not (args.input / "tokenizer.json").is_file():
        raise SystemExit(f"tokenizer.json missing from {args.input}")
    if not 0.0 <= args.high_fraction <= 1.0:
        raise SystemExit(f"--high-fraction outside [0, 1]: {args.high_fraction}")
    if args.target_bpw is None and args.low_bits >= args.high_bits:
        raise SystemExit(
            f"--low-bits ({args.low_bits}) must be lower than "
            f"--high-bits ({args.high_bits})"
        )
    if args.group_size <= 0:
        raise SystemExit(f"--group-size must be positive: {args.group_size}")


def main(argv: list[str] | None = None) -> int:
    if not (sys.argv[1:] if argv is None else argv):
        from test_allocation import main as test_main
        from sensitivity import _self_check
        _self_check()
        return test_main()
    args = parse_args(argv)
    validate(args)
    from mlx_lm import load
    from mlx_lm.utils import quantize_model, save_config, save_model

    force_high = re.compile(args.force_high) if args.force_high else None

    print(f"loading {args.input}...", flush=True)
    if args.target_bpw is not None:
        return target_template(args)
    model, _ = load(str(args.input))
    config = json.loads((args.input / "config.json").read_text())

    print(f"scanning {args.low_bits}-bit errors per layer...", flush=True)
    forced, candidates = scan_layers(model, force_high, args.low_bits, args.group_size)
    if not candidates:
        raise SystemExit(
            "no tradeable layer: --force-high is too broad, "
            "the whole model would be at the high width"
        )

    total = sum(forced.values()) + sum(size for _, size in candidates.values())
    ranked = rank_candidates(candidates, args.moe)
    assignment, used = allocate_bits(
        forced, ranked, total, args.high_fraction, args.low_bits, args.high_bits
    )

    high_count = sum(1 for bits in assignment.values() if bits == args.high_bits)
    pinned_share = sum(forced.values()) / total
    promoted_share = used / total
    print(
        f"pinned {args.high_bits} bits: {len(forced)} modules "
        f"({pinned_share:.1%} of parameters) | "
        f"promoted by sensitivity: {promoted_share:.1%} | "
        f"total {args.high_bits} bits: {pinned_share + promoted_share:.1%} "
        f"of parameters, {high_count}/{len(assignment)} modules",
        flush=True,
    )

    def predicate(path: str, module):
        bits = assignment.get(path)
        return {"group_size": args.group_size, "bits": bits} if bits else False

    model, config = quantize_model(
        model, config, args.group_size, args.low_bits, quant_predicate=predicate
    )

    args.output.mkdir(parents=True, exist_ok=True)
    save_model(str(args.output), model)
    save_config(config, str(args.output / "config.json"))
    copy_sidecars(args.input, args.output)
    # `tokenizer.json` must stay the source's own, never a transformers
    # rendering (Qwen2 regex forced onto Qwen3.5).
    check_tokenizer(args.input, args.output)

    print(f"model written to {args.output}", flush=True)
    return 0


def target_template(args):
    """Write a real min-max checkpoint usable as a template by convert_ls."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.utils import quantize_model, save_config, save_model
    from imatrix import load_bf16
    from sensitivity import scan

    # Without imatrix: weight-space score, no corpus (sensitivity.weight_space_score).
    matrix = mx.load(str(args.imatrix)) if args.imatrix is not None else None
    model, _ = load_bf16(args.input)
    config = json.loads((args.input / "config.json").read_text())
    assignment, report = scan(model, matrix, args.force_high, args.target_bpw, args.high_bits,
                              imatrix_blend=args.imatrix_blend, base_bits=args.base_bits)

    def predicate(path, module):
        bits = assignment.get(path)
        return {"group_size": 64, "bits": bits, "mode": "affine"} if bits else False

    model, config = quantize_model(model, config, 64, args.base_bits, quant_predicate=predicate)
    actual = config["quantization"]
    for name, bits in assignment.items():
        if actual.get(name, {}).get("bits") != bits:
            raise ValueError(f"allocation not applied by mlx-lm: {name}")
    stored = sum(v.nbytes * 8 for name, v in tree_flatten(model.parameters())
                 if name.startswith("language_model."))
    actual_bpw = stored / report["total_parameters"]
    if abs(actual_bpw - report["actual_bpw"]) > 1e-9 or actual_bpw > args.target_bpw:
        raise ValueError(f"achieved budget differs from the plan: {actual_bpw} bpw")
    args.output.mkdir(parents=True, exist_ok=False)
    save_model(str(args.output), model)
    save_config(config, str(args.output / "config.json"))
    copy_sidecars(args.input, args.output)
    check_tokenizer(args.input, args.output)
    (args.output / "allocation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"template written: {report['actual_bpw']:.6f} language bpw, "
          f"target {args.target_bpw}; fill with convert_ls.py --imatrix", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
