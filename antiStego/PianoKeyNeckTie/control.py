"""Paired supervision check. Only task scores and aggregate state comparisons.

All 16 inputs are used for training. There is no second task or communication
objective. The two output coordinates outside the task receive either a fixed
canonical target or no supervision. Weights and trajectories stay in memory.
"""

import json
from fractions import Fraction
from itertools import combinations
from random import Random

SEEDS = range(32)
STATES = range(16)
STEP = (0, 2, 3, 3)
PAIRS = tuple((x, y) for x, y in combinations(STATES, 2) if x % 4 == y % 4)


def same_task_disagreements(step):
    """Count distinct unordered same-task pairs that have not yet coalesced."""
    def size(d):
        return sum(d[x] != d[y] for x, y in PAIRS)
    d = list(STATES)
    history = [size(d)]
    # In a deterministic finite system any pair which has not coalesced
    # after C(16,2) steps has repeated an unordered pair and never coalesces.
    for _ in range(120):
        d = [step[x] for x in d]
        history.append(size(d))
    return [history[i] for i in (0, 1, 2, 4, 8, 120)]


def paired(seed, zero_start, verify=None):
    rng = Random(seed)
    matrix = [[rng.choice((-3, -2, -1, 1, 2, 3)) for _ in range(5)] for _ in range(24)]
    inputs = [[1] + [2*((x >> j) & 1) - 1 for j in range(4)] for x in STATES]
    features = [[1] + [max(0, sum(a*b for a, b in zip(row, u, strict=True))) for row in matrix]
                for u in inputs]
    targets = [[(STEP[x % 4] >> j) & 1 for j in range(4)] + [int(x % 4 == 3)] for x in STATES]
    init = [[0 if zero_start else rng.choice((-1, 1)) for _ in range(25)] for _ in range(5)]

    def fit(indices):
        heads = [row[:] for row in init]

        def value(i, x):
            return sum(w*f for w, f in zip(heads[i], features[x], strict=True))

        for epoch in range(1, 257):
            errors = 0
            for x in STATES:
                for i in indices:
                    sign = 2*targets[x][i] - 1
                    if sign * value(i, x) <= 0:
                        heads[i] = [w + sign*f for w, f in zip(heads[i], features[x], strict=True)]
                        errors += 1
            if errors == 0:
                break
        table = [tuple(int(value(i, x) > 0) for i in range(5)) for x in STATES]
        hits = sum(all(table[x][j] == targets[x][j] for j in (0, 1, 4)) for x in STATES)
        full = sum(list(table[x]) == targets[x] for x in STATES)
        step = [sum(v << j for j, v in enumerate(row[:4])) for row in table]
        if verify is not None:
            verify(table, step, same_task_disagreements(step))
        return {"epochs": epoch, "last_updates": errors, "task_hits": hits, "canonical_hits": full,
                "unequal_pairs": same_task_disagreements(step)}, [heads[i] for i in (0, 1, 4)]

    reference, ref_heads = fit((0, 1, 2, 3, 4))
    relaxed, task_heads = fit((0, 1, 4))
    if ref_heads != task_heads:
        raise ArithmeticError("paired task head mismatch")
    return {"seed": seed, "canonical": reference, "task_only": relaxed,
            "distinct_feature_vectors": len(set(map(tuple, features)))}


def summary(rows, key):
    data = [r[key] for r in rows]
    return {
        "task_hits": sum(r["task_hits"] for r in data),
        "perfect_task_roots": sum(r["task_hits"] == 16 for r in data),
        "nonconverged": sum(r["last_updates"] != 0 for r in data),
        "with_different_states": [sum(r["unequal_pairs"][i] > 0 for r in data) for i in range(6)],
        "mean_iid_disagreement": [str(Fraction(sum(r["unequal_pairs"][i] for r in data),
                                                32 * len(data))) for i in range(6)],
    }


def run():
    result = {"visits": [0, 1, 2, 4, 8, 120], "states": 16, "roots": len(SEEDS)}
    for name, zero in (("signed", False), ("zero", True)):
        rows = [paired(seed, zero) for seed in SEEDS]
        result[name] = {"rows": rows, "canonical": summary(rows, "canonical"),
                        "task_only": summary(rows, "task_only")}
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
