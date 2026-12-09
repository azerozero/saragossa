"""Overlap of routed experts between consecutive tokens (step 6 D).

Reads the router logits of the long golden (`router_logits.<layer>`, `[T, 512]`)
and reports, for R = 2, 3 and 4, the mean number of distinct experts among the
top-10 of R consecutive tokens (disjoint windows), averaged and then min and max
over the layers, and the multiplicity: the mean number of distinct experts serving
exactly m of the R rows (m = 1..R). A row-wise verification that reads each
distinct expert once costs `Σ_m N_m · ρ_expert(m)` times the cost of a
single expert, against 10 for a single-token step.

Usage: python -I tools/flashnext/expert_overlap.py <n2_golden_v3>/long.safetensors
"""

import sys

from safetensors import safe_open


def main(path: str, top_k: int = 10) -> None:
    with safe_open(path, "pt") as golden:
        keys = sorted(
            (k for k in golden.keys() if k.startswith("router_logits.")),
            key=lambda k: int(k.split(".")[1]),
        )
        per_rows = {2: [], 3: [], 4: []}
        multiplicity = {rows: [0.0] * (rows + 1) for rows in per_rows}
        windows = {rows: 0 for rows in per_rows}
        for key in keys:
            top = golden.get_tensor(key).float().topk(top_k, dim=-1).indices
            tokens = top.shape[0]
            for rows, means in per_rows.items():
                distinct = []
                for t in range(0, tokens - rows + 1, rows):
                    counts = {}
                    for row in top[t : t + rows].tolist():
                        for expert in row:
                            counts[expert] = counts.get(expert, 0) + 1
                    distinct.append(len(counts))
                    for m in counts.values():
                        multiplicity[rows][m] += 1
                    windows[rows] += 1
                means.append(sum(distinct) / len(distinct))
    print(f"{len(keys)} layers, {tokens} positions")
    for rows, means in per_rows.items():
        print(
            f"R = {rows}: {sum(means) / len(means):.2f} distinct experts out of {top_k * rows}"
            f" (layers: min {min(means):.1f}, max {max(means):.1f})"
        )
        shares = ", ".join(
            f"N_{m} = {multiplicity[rows][m] / windows[rows]:.2f}" for m in range(1, rows + 1)
        )
        print(f"  multiplicity: {shares}")


if __name__ == "__main__":
    main(sys.argv[1])
