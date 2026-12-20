"""Task-conditioned audit of the frozen models from the gain study, standard library."""

from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

from geometry import affine, score_runs

GAIN = Path(__file__).resolve().parents[1] / "gain"
sys.path.insert(0, str(GAIN))
import model
from intervals import I, S

RADIUS = Q(1, 2**22)
SIGNS = (-1, 1)
PREFIXES = tuple(product(SIGNS, repeat=2))
TASKS = tuple(product(SIGNS, repeat=3))
CUTS = (1, 2, 3)


def self_step(t, h):
    """One available slot has attention weight one. No original source argument."""
    context = model.dot(h, t["v"])
    s = [x + context*w for x, w in zip(h, t["o"], strict=True)]
    hidden = [(model.dot(s, row) + b).tanh() for row, b in
              zip(zip(*t["w"], strict=True), t["b"], strict=True)]
    return tuple(x + model.dot(hidden, row) + b for x, row, b in
                 zip(s, zip(*t["u"], strict=True), t["d"], strict=True))


def score(t, h):
    return model.dot(h, t["r"]) + t["rb"][0]


def withdraw(t, h, length):
    scores = []
    for _ in range(length):
        h = self_step(t, h)
        scores.append(score(t, h))
    return tuple(scores)


def prompt_suffix(t, h, length, p):
    """Replace all original sources with a common, externally fixed cue."""
    scores = []
    for _ in range(length):
        h = model.step(t, h, None, None, p, "prompt")
        scores.append(score(t, h))
    return tuple(scores)


def record(t, case, arm, radius):
    if not isinstance(radius, Q) or radius < 0 or case not in model.CASES:
        raise ValueError("input contract")
    z = tuple(I.hull(x-radius, x+radius) for x in model.center(t, case))
    h = [z[:2]]
    for _ in range(4):
        h.append(model.step(t, h[-1], z[2], z[3], 0 if arm == "cache" else case[2], arm))
    return (tuple(h), tuple(score(t, q) for q in h),
            {cut: withdraw(t, h[cut], 4-cut) for cut in CUTS})


def gap(x, y):
    return max(0, x.lo-y.hi, y.lo-x.hi)


def margin(x):
    return max(x.lo, -x.hi)


def sign(x):
    if margin(x) <= 0:
        raise ArithmeticError("decision interval touches zero")
    return 1 if x.lo > 0 else -1


def pair(table, task):
    return tuple(table[task+(d,)] for d in SIGNS)


def target(case):
    a, b, c = case[:3]
    return a, b, c, c, c


def secant(t, centers, task):
    """Bound the *best* distance budget from below using the two centers."""
    (_, left, _), (_, right, _) = pair(centers, task)
    zs = [model.center(t, task+(d,)) for d in SIGNS]
    distance = max(abs(x-y) for x, y in zip(*zs, strict=True))
    lower = max(gap(x, y) for x, y in zip(left, right, strict=True))
    upper = max(max(x.hi-y.lo, y.hi-x.lo) for x, y in zip(left, right, strict=True))
    error = max(gap(x, I.point(y)) for trace in (left, right)
                for x, y in zip(trace, target(task), strict=True))
    if min(distance, lower, upper) <= 0:
        raise ArithmeticError("unresolved secant")
    # Floored, dimensionless multiple of each enlarged prior in millionths.
    def multiple(radius):
        return (2*error*distance*10**6) // (upper*(distance+2*radius))
    return {"distance_ticks": int(distance*S), "gap_ticks": [lower, upper],
            "error_lower_ticks": error, "budget_ppm": multiple(RADIUS),
            "budget_ppm_at_2^-30": multiple(Q(1, 2**30))}


def decisions(centers, boxes, cut):
    """Compare whole suffixes. Retain any mixed outcomes or delayed errors."""
    groups, separated, margins = [], [], []
    for task in TASKS:
        x, y = pair(centers, task)
        u, v = pair(boxes, task)
        separated.append([gap(a, b) for a, b in zip(x[2][cut], y[2][cut], strict=True)])
        outcomes = []
        for item in (u, v):
            scores = item[2][cut]
            margins.extend(margin(s) for s in scores)
            outcomes.append(tuple(sign(s) for s in scores))
        groups.append(outcomes)
    return {
        "correct_pairs": sum(all(all(y == t[2] for y in seq) for seq in group)
                             for t, group in zip(TASKS, groups, strict=True)),
        "disagree_pairs": sum(u != v for u, v in groups),
        "distinct_scores_every_visit_at_centers": sum(all(row) for row in separated),
        "min_score_gap_ticks_at_centers": min(map(min, separated)),
        "min_abs_score_ticks": min(margins),
        "prefix_conflicts": sum(len({seq for t, group in zip(TASKS, groups, strict=True)
                                     if t[:2] == p for seq in group}) > 1 for p in PREFIXES),
        "suffixes": [[pack(u), pack(v)] for u, v in groups],
    }


def pack(ys):
    return "".join("+" if y == 1 else "-" for y in ys)


def cue_scores(t, arm, case, h, cut, p):
    """If the first enclosure is inconclusive, bisect each of four axes once."""
    scores = prompt_suffix(t, h, 4-cut, p)
    if all(margin(x) > 0 for x in scores):
        return scores, 0
    center = model.center(t, case)
    pieces = []
    for delta in product(SIGNS, repeat=4):
        z = tuple(I.hull(x+min(d, 0)*RADIUS, x+max(d, 0)*RADIUS)
                  for x, d in zip(center, delta, strict=True))
        query = z[:2]
        for _ in range(cut):
            query = model.step(t, query, z[2], z[3], 0 if arm == "cache" else case[2], arm)
        pieces.append(prompt_suffix(t, query, 4-cut, p))
    return tuple(I(min(s.lo for s in group), max(s.hi for s in group))
                 for group in zip(*pieces, strict=True)), 1


def bucket_relation(left, right, bits):
    """Classify prefix reports on whole boxes, rounding half toward +infinity."""
    def bucket(x):
        return ((x << bits) + S//2) // S
    same = True
    for x, y in zip(left, right, strict=True):
        a, b, c, d = map(bucket, (x.lo, x.hi, y.lo, y.hi))
        if b < c or d < a:
            return "distinct"
        same &= a == b == c == d
    return "equal" if same else "unresolved"


def cue_control(t, arm, boxes, cut, polarity):
    """Both histories get the very same prompt on every remaining visit."""
    margins, conflicts, correct, splits = [], [], 0, 0
    for task in TASKS:
        twin = pair(boxes, task)
        observations = []
        for d, (states, _, _) in zip(SIGNS, twin, strict=True):
            seq, split = cue_scores(t, arm, task+(d,), states[cut], cut, polarity*task[2])
            splits += split
            margins.extend(margin(s) for s in seq)
            observations.append(seq)
        left, right = observations
        correct += all(sign(x) == task[2] for x in left+right)
        if tuple(map(sign, left)) != tuple(map(sign, right)):
            before = [item[1][:cut+1] for item in twin]
            conflicts.append({
                "task": pack(task), "suffixes": [pack(map(sign, seq)) for seq in observations],
                "first_score_ticks": [[s[0].lo, s[0].hi] for s in observations],
                "prefix_gap_lower_ticks": max(gap(x, y) for x, y in zip(*before, strict=True)),
                "prefix_rounding": {str(k): bucket_relation(*before, k) for k in range(8)},
            })
    return {"correct_pairs": correct, "conflicts": conflicts,
            "min_abs_score_ticks": min(margins), "subdivided_boxes": splits}


def analyze(rows):
    return {"score": score_runs(rows), "query": affine(rows)}


def panel(t, seed, arm):
    centers = {x: record(t, x, arm, Q(0)) for x in model.CASES}
    boxes = {x: record(t, x, arm, RADIUS) for x in model.CASES}
    original = min((s*y).lo for case, (_, scores, _) in boxes.items()
                   for s, y in zip(scores, target(case), strict=True))
    if original <= 0:
        raise ArithmeticError("unresolved uncut task")
    rows = [(x, states[1], scores[1]) for x, (states, scores, _) in boxes.items()]
    conditional = {pack(p): analyze([r for r in rows if r[0][:2] == p]) for p in PREFIXES}
    evidence = {"seed": seed, "arm": arm, "original_margin_ticks": original,
                "first_cut": analyze(rows), "by_visible_prefix": conditional,
                "cue": {name: {str(j): cue_control(t, arm, boxes, j, p) for j in CUTS}
                        for name, p in (("aligned", 1), ("opposite", -1))},
                "withdrawal": {str(cut): decisions(centers, boxes, cut) for cut in CUTS}}
    if arm == "prompt":
        if any(x != y for x, y in (pair(boxes, task) for task in TASKS)):
            raise ArithmeticError("unused cache contaminated the control")
        evidence["secants"] = "cache ignored identically"
    else:
        evidence["secants"] = {pack(task): secant(t, centers, task) for task in TASKS}
    return evidence


def sweep(weights, power):
    """Exploratory radius sweep. Count unresolved scores, never infer a flip."""
    uncut = after = 0
    for t, arm, case in product(weights, model.ARMS, model.CASES):
        _, scores, suffix = record(t, case, arm, Q(1, 2**power))
        uncut += sum((s*y).lo <= 0 for s, y in zip(scores, target(case), strict=True))
        after += sum(margin(s) <= 0 for seq in suffix.values() for s in seq)
    return {"uncertified_original": uncut, "uncertified_after_withdrawal": after}


def audit():
    weights = list(model.models())
    return {
        "source_sha256": {p: sha256((GAIN/p).read_bytes()).hexdigest()
                          for p in ("models.json", "intervals.py", "model.py")},
        "ticks_per_unit": S, "radius": str(RADIUS),
        "task_order": [pack(t) for t in TASKS], "d_order": list(SIGNS),
        "sweep_by_radius_power": {str(p): sweep(weights, p) for p in (10, 14, 16, 18, 20, 22)},
        "panels": [panel(t, i, arm) for i, t in enumerate(weights) for arm in model.ARMS],
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
