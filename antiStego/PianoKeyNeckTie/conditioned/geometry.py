"""Finite witnesses for reading the required next answer at the first cut."""

from itertools import combinations, pairwise, product
from math import gcd


def score_runs(rows):
    """Exact minimum number of boundaries for an interval classifier.

    Each row is (case, query, score). A reversed ordering of overlapping
    unlike labels could invalidate the count. Reject any such ambiguity.
    """
    intervals = sorted((s.lo, s.hi, case[2]) for case, _, s in rows)
    if not intervals:
        raise ValueError("empty task")
    runs = []
    for lo, hi, label in intervals:
        if not runs:
            runs.append([lo, hi, label])
        elif label == runs[-1][2]:
            runs[-1][1] = max(hi, runs[-1][1])
        elif lo <= runs[-1][1]:
            raise ArithmeticError("opposite labels overlap")
        else:
            runs.append([lo, hi, label])
    gaps = [b[0] - a[1] for a, b in pairwise(runs)]
    return {"boundaries": len(gaps), "min_gap_ticks": min(gaps, default=None),
            "start": runs[0][2]}


def orientation(a, b, c):
    """Sign of twice the oriented area. Return 0 for any ambiguity."""
    area = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    return int(area.lo > 0) - int(area.hi < 0)


def crosses(a, b, c, d):
    return (orientation(a, b, c) * orientation(a, b, d) == -1 and
            orientation(c, d, a) * orientation(c, d, b) == -1)


def directions(rows):
    """Propose directions from point midpoints. Every test uses full boxes."""
    yield 1, 0
    yield 0, 1
    centers = [(h[0].lo+h[0].hi, h[1].lo+h[1].hi) for _, h, _ in rows]
    for (x, y), (u, v) in combinations(centers, 2):
        dx, dy = x-u, y-v
        div = gcd(dx, dy)
        if div:
            yield dx//div, dy//div
            yield -dy//div, dx//div


def projection_bounds(rows, normal):
    """Upper bound for c=-1 and lower bound for c=+1, in score ticks."""
    if {case[2] for case, _, _ in rows} != {-1, 1}:
        raise ValueError("need two classes")
    projected = [(case[2], h[0]*normal[0] + h[1]*normal[1]) for case, h, _ in rows]
    return (max(s.hi for c, s in projected if c == -1),
            min(s.lo for c, s in projected if c == 1))


def affine(rows):
    """Strict separator, or a certificate that the two hulls intersect."""
    for dx, dy in directions(rows):
        for normal in ((dx, dy), (-dx, -dy)):
            lo, hi = projection_bounds(rows, normal)
            if lo < hi:
                return {"status": "separated", "normal": list(normal),
                        "negative_upper_ticks": lo, "positive_lower_ticks": hi}
    sides = [list(combinations([i for i, (case, _, _) in enumerate(rows)
                                if case[2] == c], 2)) for c in (-1, 1)]
    for left, right in product(*sides):
        if crosses(*(rows[i][1] for i in left+right)):
            return {"status": "crossing", "cases": [list(rows[i][0]) for i in left+right]}
    # Tangency, containment and unsuccessful candidate searches are inconclusive.
    return {"status": "unresolved"}
