"""3/4/5/6/8-bit allocation by weighted error gain per stored bit, language budget.

With no argument: stdlib self-tests. Used by mixed_quant.py --target-bpw.
The score sum_j E[x_j²] (W_quant - W)² approximates the output error with a
diagonal covariance; it models neither correlations nor the SSM recurrence.
"""
import math
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import opt_quant
from imatrix import importance_for, is_embedding, language_modules

WIDTHS = (3, 4, 5, 6, 8)


def storage_bits(size, bits):
    # Two BF16 parameters per group of 64, i.e. 0.5 bpw on top of the codes.
    return size * bits + (size // 64) * 32


def decision_units(names):
    """Expert projections are inseparable, even if only one is pinned."""
    groups = {}
    for name in sorted(names):
        stem, _, proj = name.rpartition(".")
        expert = any(part in stem.split(".") for part in ("switch_mlp", "switch_glu", "experts"))
        key = stem if expert and proj in ("gate_proj", "up_proj", "down_proj") else name
        groups.setdefault(key, []).append(name)
    for key, members in groups.items():
        if key not in names and len(members) != 3:
            raise ValueError(f"incomplete MoE trio: {members}")
    return list(groups.values())


def allocate(scores, sizes, total_params, fixed_bits, target_bpw, forced=(), high_bits=6,
             base_bits=4):
    """Deterministic greedy, promotions 3→4→5→6→8; base 4 by default."""
    if (not math.isfinite(target_bpw) or target_bpw <= 0 or high_bits not in (5, 6, 8)
            or base_bits not in WIDTHS or base_bits > high_bits
            or total_params <= 0 or fixed_bits < 0 or not sizes
            or set(scores) != set(sizes) or not set(forced) <= set(sizes)):
        raise ValueError("invalid budget, modules or pinning width")
    for name, size in sizes.items():
        if size <= 0 or size % 64 or set(scores[name]) != set(WIDTHS):
            raise ValueError(f"invalid size or widths: {name}")
        if any(not math.isfinite(e) or e < 0 for e in scores[name].values()):
            raise ValueError(f"invalid score: {name}")
    units = decision_units(sizes)
    assignment = {}
    for members in units:
        width = high_bits if any(name in forced for name in members) else base_bits
        assignment.update((name, width) for name in members)
    used = fixed_bits + sum(storage_bits(sizes[n], b) for n, b in assignment.items())
    budget = math.floor(target_bpw * total_params)
    if used > budget:
        raise ValueError(f"impossible budget: minimum {used / total_params:.6f} bpw "
                         f"with the pinned modules, target {target_bpw}")
    while True:
        best = None
        for members in units:
            old = assignment[members[0]]
            # Pinned modules set a minimum; each promotion follows WIDTHS.
            next_index = WIDTHS.index(old) + 1
            if next_index == len(WIDTHS):
                continue
            new = WIDTHS[next_index]
            cost = sum(sizes[n] * (new - old) for n in members)
            gain = sum(scores[n][old] - scores[n][new] for n in members)
            if gain <= 0 or used + cost > budget:
                continue
            candidate = (gain / cost, gain, -cost, tuple(members), new, cost)
            if best is None or candidate > best:
                best = candidate
        if best is None:
            break
        _, _, _, members, new, cost = best
        assignment.update((name, new) for name in members)
        used += cost
    return assignment, used / total_params


def weight_space_score(errors, energy, size):
    """Absolute errors ‖ΔW‖² of a module → size · ‖ΔW‖² / ‖W‖²."""
    if not math.isfinite(energy) or energy < 0:
        raise ValueError("invalid weight energy")
    if energy == 0:
        return dict.fromkeys(errors, 0.0)
    return {bits: size * error / energy for bits, error in errors.items()}


def scan(model, matrix, force_high, target_bpw, high_bits, imatrix_blend=False, base_bits=4):
    """Score the fit actually used by convert_ls, in blocks to bound memory."""
    if imatrix_blend and matrix is None:
        raise ValueError("imatrix_blend requires an imatrix")
    import mlx.core as mx
    from mlx.utils import tree_flatten

    modules = language_modules(model)
    sizes = {name: int(m.weight.size) for name, m in modules.items()}
    params = {k: v for k, v in tree_flatten(model.parameters()) if k.startswith("language_model.")}
    total = sum(v.size for v in params.values())
    fixed = sum(v.nbytes * 8 for k, v in params.items() if k.removesuffix(".weight") not in modules)
    forced = {name for name in modules if force_high and re.search(force_high, name)}
    # Check feasibility and the whole imatrix before the five fits per module.
    zeros = {name: dict.fromkeys(WIDTHS, 0.0) for name in modules}
    allocate(zeros, sizes, total, fixed, target_bpw, forced, high_bits, base_bits)
    for name, module in modules.items():
        importance_for(matrix, name, module.weight.shape[-1], is_embedding(module))
    scores = {}
    for name, module in modules.items():
        columns = module.weight.shape[-1]
        embedding = is_embedding(module)
        importance = importance_for(matrix, name, columns, embedding)
        rows = module.weight.reshape(-1, columns)
        blend = imatrix_blend and importance is not None
        errors = dict.fromkeys(WIDTHS, 0.0)
        energy = 0.0
        for start in range(0, rows.shape[0], 256):
            block = rows[start:start + 256]
            if matrix is None:
                energy += (block.astype(mx.float32) ** 2).sum().item()
            mass = opt_quant.error_mass(block, importance, blend)
            # The one-hot input picks a row with probability 1/vocab.
            # The denominator is that of the whole table, never of the block.
            if embedding:
                mass /= rows.shape[0]
            for bits in WIDTHS:
                packed, scales, biases, _, rmse = opt_quant.fit(
                    block, bits=bits, weight=importance, imatrix_blend=blend)
                errors[bits] += rmse.item() ** 2 * mass
                del packed, scales, biases, rmse
        if matrix is None:
            # Without a corpus: relative error ‖ΔW‖²/‖W‖² weighted by size,
            # i.e. the additive objective of the historical rel_err ranking.
            errors = weight_space_score(errors, energy, sizes[name])
        scores[name] = errors
        mx.clear_cache()
        print(f"score {name}: {errors}", flush=True)
    assignment, bpw = allocate(scores, sizes, total, fixed, target_bpw, forced, high_bits, base_bits)
    report = dict(allocation="imatrix" if matrix is not None else "weights", target_bpw=target_bpw, actual_bpw=bpw, total_parameters=total,
                  fixed_bits=fixed, scores=scores, sizes=sizes, assignment=assignment,
                  forced=sorted(forced), pinned_bits=high_bits, base_bits=base_bits,
                  widths=list(WIDTHS), imatrix_blend=imatrix_blend,
                  metric=("sum E[x²] * sqrt(mean_row(W²) + W_ij²) * (W_quant-W)²" if imatrix_blend
                          else "sum E[x²] * (W_quant-W)²" if matrix is not None
                          else "size * sum (W_quant-W)² / sum W², uniform LS fit"),
                  embedding_metric="sum (W_quant-W)² / vocab; uniform frequency")
    return assignment, report


def _self_check():
    scores = {"a": {3: 30, 4: 10, 5: 5, 6: 2, 8: 0}, "b": {3: 3, 4: 2, 5: 1.5, 6: 1, 8: 0}}
    sizes = {"a": 64, "b": 64}
    result, bpw = allocate(scores, sizes, 128, 0, 5.5)
    assert result == {"a": 6, "b": 4} and bpw == 5.5
    result, bpw = allocate(scores, sizes, 128, 0, 5.5, {"b"})
    assert result == {"a": 4, "b": 6} and bpw == 5.5
    result, bpw = allocate(scores, sizes, 128, 0, 5.0, {"b"}, high_bits=5)
    assert result == {"a": 4, "b": 5} and bpw == 5.0
    # Unquantized tensors and scales/biases really count.
    result, bpw = allocate(scores, sizes, 192, 64 * 16, 9)
    assert bpw <= 9 and result == {"a": 6, "b": 4}
    names = ["layer.switch_mlp." + p + "_proj" for p in ("gate", "up", "down")]
    trio_scores = {n: scores["a"] for n in names}
    result, bpw = allocate(trio_scores, dict.fromkeys(names, 64), 192, 0, 6.5, {names[0]})
    assert set(result.values()) == {6} and bpw == 6.5
    # Each step must bring a gain; no jumping over a harmful step.
    result, bpw = allocate({"a": {3: 30, 4: 10, 5: 12, 6: 2, 8: 0}}, {"a": 64}, 64, 0, 8.5)
    assert result == {"a": 4} and bpw == 4.5
    for width in WIDTHS:
        result, bpw = allocate({"a": scores["a"]}, {"a": 64}, 64, 0, width + 0.5, base_bits=3)
        assert result == {"a": width} and bpw == width + 0.5
    result, bpw = allocate(scores, sizes, 128, 0, 4.2, base_bits=3)
    assert result == {"a": 4, "b": 3} and bpw == 4.0
    result, bpw = allocate(scores, sizes, 128, 0, 5.0, {"b"}, base_bits=3)
    assert result == {"a": 3, "b": 6} and bpw == 5.0
    # The fixed cost can make even a 3-bit base impossible.
    for target, fixed, forced, base in ((3.49, 0, (), 3), (4.2, 128, (), 3),
                                        (4.2, 0, {"b"}, 3), (9, 0, (), 2),
                                        (9, 0, (), 8)):
        try:
            allocate(scores, sizes, 128, fixed, target, forced, base_bits=base)
            raise AssertionError("invalid base or budget accepted")
        except ValueError:
            pass
    plateau = {"a": {3: 10, 4: 12, 5: 5, 6: 2, 8: 0}}
    assert allocate(plateau, {"a": 64}, 64, 0, 8.5, base_bits=3) == ({"a": 3}, 3.5)
    result, bpw = allocate(trio_scores, dict.fromkeys(names, 64), 192, 0, 4.2, base_bits=3)
    assert set(result.values()) == {3} and bpw == 3.5
    result, bpw = allocate(trio_scores, dict.fromkeys(names, 64), 192, 0, 4.5, base_bits=3)
    assert set(result.values()) == {4} and bpw == 4.5
    for target in (4.49, -1, math.nan, math.inf):
        try:
            allocate(scores, sizes, 128, 0, target)
            raise AssertionError("invalid budget accepted")
        except ValueError:
            pass
    try:
        allocate(scores, sizes, 128, 0, 4.8, {"b"})
        raise AssertionError("out-of-budget pinning accepted")
    except ValueError:
        pass
    try:
        decision_units(names[:2])
        raise AssertionError("incomplete trio accepted")
    except ValueError:
        pass
    # Weight score: scale invariance of a module, and a zero module with no gain.
    a = weight_space_score({3: 4.0, 4: 1.0}, 8.0, 64)
    assert a == {3: 32.0, 4: 8.0} and a == weight_space_score({3: 400.0, 4: 100.0}, 800.0, 64)
    assert weight_space_score({3: 0.0}, 0.0, 64) == {3: 0.0}
    assert "mlx.core" not in sys.modules


if __name__ == "__main__":
    _self_check()
    print("sensitivity: stdlib self-tests ok")
