#!/usr/bin/env python3
"""Tests of the bit-allocation logic, with no dependency on MLX.

Ranking and allocation carry the whole method: an error here yields a
silently degraded model or one stripped of its fast kernels. These tests
do not import `mlx`; they extract the two pure functions from the module so as to
run on a machine without Apple Silicon (and therefore in CI).

    python3 test_allocation.py
"""

from __future__ import annotations

import ast
import collections
import sys
from pathlib import Path

MODULE = Path(__file__).with_name("mixed_quant.py")
PURE_FUNCTIONS = ("rank_candidates", "allocate_bits")


def load_pure_functions():
    """Extract the pure functions of `mixed_quant.py` without running its imports.

    Importing the module would trigger `import mlx.core`, unavailable outside Apple
    Silicon; so we compile only the definitions that do not depend on it.
    """
    tree = ast.parse(MODULE.read_text())
    kept = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in PURE_FUNCTIONS
    ]
    missing = set(PURE_FUNCTIONS) - {node.name for node in kept}
    if missing:
        raise AssertionError(f"fonctions absentes de {MODULE.name}: {sorted(missing)}")

    namespace = {"collections": collections}
    exec(compile(ast.Module(body=kept, type_ignores=[]), str(MODULE), "exec"), namespace)
    return namespace["rank_candidates"], namespace["allocate_bits"]


rank_candidates, allocate_bits = load_pure_functions()


def test_ranks_by_descending_sensitivity() -> None:
    candidates = {"a": (0.1, 100), "b": (0.4, 100), "c": (0.3, 100), "d": (0.2, 100)}
    ranked = rank_candidates(candidates, group_trios=False)
    assert [names[0] for _, _, names in ranked] == ["b", "c", "d", "a"]


def test_budget_promotes_only_most_sensitive() -> None:
    candidates = {"a": (0.1, 100), "b": (0.4, 100), "c": (0.3, 100), "d": (0.2, 100)}
    ranked = rank_candidates(candidates, group_trios=False)
    assignment, used = allocate_bits({}, ranked, 400, 0.5, 3, 4)

    assert assignment == {"b": 4, "c": 4, "d": 3, "a": 3}
    assert used == 200, "a 50% budget over 400 parameters promotes 200"


def test_forced_layers_bypass_budget() -> None:
    # Pinned layers come out at the high width even if the budget is zero.
    candidates = {"a": (0.9, 100)}
    ranked = rank_candidates(candidates, group_trios=False)
    assignment, used = allocate_bits({"embed": 50}, ranked, 150, 0.0, 3, 4)

    assert assignment["embed"] == 4, "a pinned module ignores the budget"
    assert assignment["a"] == 3
    assert used == 0, "the budget only counts sensitivity promotions"


def test_per_layer_mode_can_split_a_trio() -> None:
    # Checks that the ungrouped mode does produce the mismatch that `--moe`
    # exists to prevent: without this finding, the next test would prove nothing.
    candidates = {
        "l0.switch_mlp.gate_proj": (0.9, 100),
        "l0.switch_mlp.up_proj": (0.1, 100),
        "l0.switch_mlp.down_proj": (0.1, 100),
    }
    ranked = rank_candidates(candidates, group_trios=False)
    assignment, _ = allocate_bits({}, ranked, 300, 1 / 3, 3, 4)

    widths = {bits for name, bits in assignment.items() if name.startswith("l0")}
    assert len(widths) > 1, "per-layer mode must be able to mismatch a trio"


def test_moe_mode_keeps_every_trio_uniform() -> None:
    # Critical invariant: the fused expert kernels require gate/up/down of the
    # same width. A mismatched trio drops measured decoding from >=140
    # to 95 tok/s, with no visible error.
    candidates = {
        "l0.switch_mlp.gate_proj": (0.9, 100),
        "l0.switch_mlp.up_proj": (0.1, 100),
        "l0.switch_mlp.down_proj": (0.1, 100),
        "l1.switch_mlp.gate_proj": (0.2, 100),
        "l1.switch_mlp.up_proj": (0.2, 100),
        "l1.switch_mlp.down_proj": (0.2, 100),
    }
    ranked = rank_candidates(candidates, group_trios=True)
    assignment, _ = allocate_bits({}, ranked, 600, 0.5, 3, 4)

    for layer in ("l0", "l1"):
        widths = {bits for name, bits in assignment.items() if name.startswith(layer)}
        assert len(widths) == 1, f"trio {layer} mismatched: {widths}"

    assert assignment["l0.switch_mlp.gate_proj"] == 4, "most sensitive trio promoted"
    assert assignment["l1.switch_mlp.gate_proj"] == 3


def test_moe_ranks_trios_by_weighted_error() -> None:
    # The error of a trio is the size-weighted mean: a very sensitive
    # but tiny projection must not promote the whole trio.
    candidates = {
        "big.switch_mlp.gate_proj": (0.5, 1000),
        "big.switch_mlp.up_proj": (0.5, 1000),
        "small.switch_mlp.gate_proj": (0.9, 1),
        "small.switch_mlp.up_proj": (0.1, 1000),
    }
    ranked = rank_candidates(candidates, group_trios=True)
    assert ranked[0][2][0].startswith("big"), "the globally most sensitive trio first"


def test_default_force_high_follows_architecture() -> None:
    # The pinning default can be read from the source without importing `mlx`. The
    # MoE recipe applied to a dense model would pin all of attention: measured
    # 55.7% of parameters and 4.35 bpw instead of 4.06 on a 0.6B.
    source = MODULE.read_text()
    assert 'DENSE_FORCE_HIGH = r"embed|lm_head"' in source, "minimal dense default expected"
    assert "MOE_FORCE_HIGH" in source, "distinct MoE recipe expected"
    assert (
        "MOE_FORCE_HIGH if args.moe else DENSE_FORCE_HIGH" in source
    ), "the default must be derived from the --moe mode, never fixed"

    dense_start = source.index("DENSE_FORCE_HIGH = ")
    dense_line = source[dense_start : source.index("\n", dense_start)]
    for structural in ("linear_attn", "self_attn", "shared_expert"):
        assert structural not in dense_line, (
            f"{structural} must not be pinned on a dense model"
        )


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\n{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
