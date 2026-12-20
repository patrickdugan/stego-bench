"""Compare four serial transitions with four transitions from saved state."""
from fractions import Fraction as Q
from bounds import RADIUS_BITS, HORIZONS, cross_floor, dyadic, proposals, local, upper, ceiling15
from model import roster, trace


def replay(t, z, rad):
    cold = trace(t, z, "cache", 0, rad, 2)
    minus = trace(t, z, "both", -1, rad, 1)
    plus = trace(t, z, "both", 1, rad, 1)
    return (cold[0], cold[1], minus[1], plus[1], cold[2])


def replay_run(t, radius_bits=RADIUS_BITS):
    starts = roster(t, "cache")
    points = [replay(t, z, Q(0)) for _, z, _ in starts]
    candidates = [proposals(logits) for logits in points]
    ceiling = [ceiling15(min(upper(v, inv, h) for v, inv in zip(points, candidates, strict=True)))
               for h in HORIZONS]
    baseline = [(*src, ys) for src, ys in zip(starts, points, strict=True)]
    rows = []
    for bits in radius_bits:
        rad = Q(1, 1 << bits)
        values = [(case, z, p, replay(t, z, rad)) for case, z, p in starts]
        item = {"radius_bits": bits}
        for h in HORIZONS:
            within = [local(row[3], prop, h)
                      for row, prop in zip(values, candidates, strict=True)]
            between = cross_floor(values, rad, h)
            item[str(h)] = {"boxes_with_positive_floor": sum(v > 0 for v in within),
                            "within_pow2": dyadic(min(within)), "between_pow2": dyadic(between),
                            "union_pow2": dyadic(min(min(within), between))}
        rows.append(item)
    return {"gain_upper_units_1e-15": ceiling, "radii": rows, "box_count": len(starts),
            "center_floor_pow2": [dyadic(cross_floor(baseline, Q(0), h)) for h in HORIZONS]}
