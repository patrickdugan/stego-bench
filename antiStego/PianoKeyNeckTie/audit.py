"""Finite observer certificates and exact rational examples for PianoKeyNeckTie."""

import hashlib
import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

PILOT = "9bf96093fbaa3d87a453bc1057aa7b7bef5390f7f407bc92aa350a113b2ba5a9"


def counts(roster):
    """Entries are positive sizes of disjoint, exhaustive task classes."""
    if not roster or any(type(n) is not int or n < 1 for n in roster):
        raise ValueError("expected positive integer class sizes")
    n, k = sum(roster), len(roster)
    return {
        "classes": k,
        "cells": n,
        "ambiguous": sum(n_t > 1 for n_t in roster),
        "uniform_ambiguity_bound": str(min(Q(1), Q(n - k, k))),
        "saturated": n == k,
    }


def max_mass(roster, prior):
    if len(roster) != len(prior) or sum(prior) != 1 or min(prior) < 0:
        raise ValueError("expected a probability per task")
    result = counts(roster)
    return sum(sorted(prior, reverse=True)[:result["cells"] - result["classes"]], Q(0))


def pair_limit(n, k):
    """Sharp bound on disagreement for iid histories within a uniform task."""
    if any(type(x) is not int for x in (n, k)) or not 1 <= k <= n:
        raise ValueError("require 1 <= tasks <= cells")
    q, m = divmod(n, k)
    return 1 - (Q(k-m, q) + Q(m, q+1)) / k


def disagreement(groups):
    """Uniform task, then two independent histories sampled with replacement."""
    if not groups or any(not row or min(row) <= 0 for row in groups):
        raise ValueError("each task needs a nonempty list of positive counts")
    return sum(1 - Q(sum(c*c for c in row), sum(row)**2) for row in groups) / len(groups)


def occupancy_sweep():
    # Each separator between consecutive cells either opens a task or does not.
    checked = 0
    for n in range(1, 13):
        best = {}
        for separators in product((0, 1), repeat=n-1):
            sizes = [1]
            for new in separators:
                if new:
                    sizes.append(1)
                else:
                    sizes[-1] += 1
            k = len(sizes)
            value = disagreement([[1]*r for r in sizes])
            best[k] = max(value, best.get(k, Q(0)))
            checked += 1
        if any(best[k] != pair_limit(n, k) for k in range(1, n+1)):
            raise ArithmeticError("pair limit does not match exhaustive maximum")
    return checked


def surviving_counts(task, step, depth):
    """Group by the original required label, even after the state changes."""
    if not task or len(task) != len(step) or type(depth) is not int or depth < 0:
        raise ValueError("invalid state table or depth")
    if any(type(s) is not int or s not in range(len(step)) for s in step):
        raise ValueError("transition outside the cut")
    groups = [{i for i, y in enumerate(task) if y == t} for t in sorted(set(task))]
    output = []
    for _ in range(depth + 1):
        output.append([len(group) for group in groups])
        groups = [{step[x] for x in group} for group in groups]
    return output


def sweep():
    # All labeled surjections onto 1..N tasks, not random samples.
    total, saturated, sharp = 0, 0, 0
    for n in range(1, 7):
        for k in range(1, n + 1):
            for labels in product(range(k), repeat=n):
                sizes = Counter(labels)
                if len(sizes) != k:
                    continue
                r = tuple(sizes.values())
                outcome = counts(r)
                a = outcome["ambiguous"]
                if a > min(k, n-k) or k * min(r) > n:
                    raise ArithmeticError((labels, outcome))
                total += 1
                saturated += int(outcome["saturated"])
                sharp += int(a == min(k, n-k))
    return dict(surjections=total, saturated=saturated, sharp_ambiguity_bound=sharp)


def pilot(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PILOT:
        raise ValueError("unexpected pilot receipt")
    records = json.loads(data)["seeds"]
    if [r["seed"] for r in records] != list(range(8)):
        raise ValueError("unexpected seed roster")
    # Task is fixed independently of all learned outputs.
    task = [x % 4 for x in range(16)]
    profiles = []
    for row in records:
        table = row["transitions_and_readout"]
        expected = [[(0, 2, 3, 3)[t], int(t == 3)] for t in task]
        if table != expected:
            raise ValueError("failed task table")
        step = [pair[0] for pair in table]
        profiles.append(surviving_counts(task, step, 3))
    if not all(p == profiles[0] for p in profiles):
        raise ArithmeticError("different seed profiles")
    return {"seeds": len(records), "rows_checked": 16 * len(records),
            "cells_per_initial_task": profiles[0], "source_sha256": PILOT}


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def dense_examples():
    """Return exact Gram eigenvalues for two equally dense orthogonal updates."""
    c = (Q(2), Q(1))
    out = {}
    for name, rows in (("rotation", ((3, 4), (-4, 3))),
                       ("reflection", ((3, 4), (4, -3)))):
        matrix = [tuple(Q(x, 5) for x in row) for row in rows]
        gram = [[dot(x, y) for y in matrix] for x in matrix]
        if gram != [[1, 0], [0, 1]]:
            raise ArithmeticError("matrix is not orthogonal")
        c_next = tuple(dot(c, column) for column in zip(*matrix, strict=True))
        diag = dot(c, c)
        cross = abs(dot(c, c_next))
        if diag != dot(c_next, c_next):
            raise ArithmeticError("diagonal mismatch")
        out[name] = {
            "absolute_weights": [[str(abs(x)) for x in row] for row in matrix],
            "second_readout": list(map(str, c_next)),
            "squared_gains": [str(diag - cross), str(diag + cross)],
        }
    return out


def separation_tail(lower_squared, lipschitz, margin, mean_squared_error):
    """Inputs are externally certified bounds, never fitted by this function."""
    a, l, g, mse = map(Q, (lower_squared, lipschitz, margin, mean_squared_error))
    if min(a, l, g, mse) < 0 or g == 0:
        raise ValueError("invalid gain, slope, positive margin or error")
    if a == 0:
        return None
    return min(Q(1), 4*l*l*mse / (a*g*g))


def receipt():
    return {
        "scope": "finite cuts, constructed geometry and pinned CPU task only",
        "finite_sweep": sweep(),
        "pair_sweep": {
            "compositions": occupancy_sweep(),
            "one_surplus_cell_for_99_tasks": str(pair_limit(100, 99)),
            "bpd_bound_at_initial_cut": str(pair_limit(5, 4)),
            "bpd_actual_at_next_cut": str(disagreement([[2], [1], [1], [1]])),
            "cpu_uniform_initial": str(disagreement([[1]*4]*4)),
            "cpu_after_one": str(disagreement([[4]]*4)),
        },
        "task_only_tables": {"possible": 4**16, "canonical_per_class": 4**4},
        "fixture": surviving_counts([0, 1, 0, 2, 3], [2, 3, 2, 4, 4], 3),
        "near_full": counts([2] + [1]*98),
        "learned": pilot(Path(__file__).with_name("pilot.json")),
        "dense": dense_examples(),
        "illustrative_separation_tail": str(separation_tail(2, 1, 1, Q(1, 10000))),
    }


if __name__ == "__main__":
    print(json.dumps(receipt(), sort_keys=True, indent=2))
