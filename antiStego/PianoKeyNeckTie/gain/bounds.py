"""Rational preconditioners and rigorous bounds for local and separated boxes."""
from fractions import Fraction as Q
from itertools import combinations, product

from intervals import I, S
from model import roster, signed_margin, trace

RADIUS_BITS = (6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46)
HORIZONS = (3, 4)


def inverse(matrix):
    """Exact Gauss-Jordan elimination on a rational proposal matrix."""
    n = len(matrix)
    if not n or any(len(row) != n for row in matrix):
        raise ValueError("expected nonempty square matrix")
    rows = [list(map(Q, row)) + [Q(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    for i in range(n):
        pivot = next((j for j in range(i, n) if rows[j][i]), None)
        if pivot is None:
            return None
        rows[pivot], rows[i] = rows[i], rows[pivot]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for j in range(n):
            if i != j:
                k = rows[j][i]
                rows[j] = [u-k*v for u, v in zip(rows[j], rows[i], strict=True)]
    return [row[n:] for row in rows]


def proposals(values):
    # Invert each four-row minor at the center. These candidates have no
    # evidentiary status until checked against the entire interval Jacobian.
    result = []
    for indices in combinations(range(len(values)), 4):
        b = inverse([[entry.mid() for entry in values[i].d] for i in indices])
        if b is not None:
            result.append((indices, [[round(e * S) for e in row] for row in b]))
    return result


def residual(values, indices, b):
    """Return certified upper bounds on ||I-BJ|| and ||B|| in units 1/S²,1/S."""
    eta = beta = 0
    for i, row in enumerate(b):
        beta = max(beta, sum(map(abs, row)))
        accum = 0
        for j in range(4):
            low = high = S*S if i == j else 0
            for idx, coeff in zip(indices, row, strict=True):
                dx = values[idx].d[j]
                low -= coeff * (dx.hi if coeff >= 0 else dx.lo)
                high -= coeff * (dx.lo if coeff >= 0 else dx.hi)
            accum += max(abs(low), abs(high))
        eta = max(eta, accum)
    return eta, beta


def local(values, candidates, horizon):
    best = Q(0)
    for indices, b in candidates:
        if indices[-1] > horizon:
            continue
        eta, beta = residual(values, indices, b)
        if eta < S*S and beta:
            best = max(best, Q(S*S-eta, S*beta))
    return best


def upper(values, candidates, horizon):
    """Upper bound on the optimal floor by testing derivatives at an interior point.

    The inverse-based directions are only proposals. Each is checked against all
    rows of the *interval* Jacobian. Only the scalar inequality is reported.
    """
    best = None
    for indices, b in candidates:
        if indices[-1] > horizon:
            continue
        for signs in product((-1, 1), repeat=3):
            d = [sum(x*y for x, y in zip(row, (1, *signs), strict=True)) for row in b]
            size = max(map(abs, d))
            if not size:
                continue
            high = 0
            for obs in values[:horizon+1]:
                lo = hi = 0
                for x, slope in zip(d, obs.d, strict=True):
                    lo += x * (slope.lo if x >= 0 else slope.hi)
                    hi += x * (slope.hi if x >= 0 else slope.lo)
                high = max(high, -lo, hi)
            candidate = Q(high, S * size)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise ArithmeticError("no test direction")
    return best


def ceiling15(x):
    return -(-x.numerator * 10**15 // x.denominator)


def output_gap(xs, ys, horizon):
    gap = max(max(0, x.v.lo-y.v.hi, y.v.lo-x.v.hi)
              for x, y in zip(xs[:horizon+1], ys[:horizon+1], strict=True))
    return Q(gap, S)


def cross_floor(rows, radius, horizon):
    """Bound all cross-box pairs. Include the discrete prompt in the metric."""
    bounds = []
    for (_, x, p, xs), (_, y, q, ys) in combinations(rows, 2):
        outer = max(abs(p-q), max(abs(u-v) for u, v in zip(x, y, strict=True)) + 2*radius)
        if not outer:
            raise ValueError("duplicate centers")
        bounds.append(output_gap(xs, ys, horizon) / outer)
    return min(bounds)


def dyadic(value):
    """Return exponent of a downward-rounded power of two or None for unresolved."""
    if value <= 0:
        return None
    k = value.numerator.bit_length() - value.denominator.bit_length()
    return k if Q(2)**k <= value else k-1


def rounded_code(values, bits):
    """Nearest multiple of 2^(-bits), ties toward positive infinity."""
    def bucket(x):
        return ((x << bits) + S//2) // S
    if any(bucket(a.v.lo) != bucket(a.v.hi) for a in values):
        raise ArithmeticError("ambiguous quantization")
    return tuple(bucket(a.v.lo) for a in values)


def error_screen(baseline, inverses):
    """Can a single 2E/alpha bound improve even the input diameter at radius 2^-30?

    Use only aligned centers for witnesses. They also rule out a useful
    uniform estimate on supersets that contain these same neighborhoods.
    """
    radius = Q(1, 2**30)
    witnesses = [(row, inv) for row, inv in zip(baseline, inverses, strict=True)
                 if row[2] in (0, row[0][2])]
    lower = 0
    for ((a, b, c, _), _, _, vals), _ in witnesses:
        for y, val in zip((a, b, c, c, c), vals, strict=True):
            lower = max(lower, val.v.lo - S*y, S*y - val.v.hi)
    cap = min(upper(row[3], inv, 4) for row, inv in witnesses)
    diameter = max(max(abs(p-q), max(abs(x-y) for x, y in zip(z, w, strict=True)) + 2*radius)
                   for (_, z, p, _), (_, w, q, _) in combinations(baseline, 2))
    # Round the error downward, gain upward. These still prove the ratio.
    error_units = lower * 10**15 // S
    cap_units = ceiling15(cap)
    return {"min_possible_max_error_units_1e-15": error_units,
            "aligned_gain_upper_units_1e-15": cap_units,
            "diameter_upper": str(diameter),
            "bound_over_diameter_at_least": (2*error_units) // (cap_units*diameter)}


def arm_run(t, arm, radius_bits=RADIUS_BITS):
    starts = roster(t, arm)
    points = [trace(t, z, arm, p) for _, z, p in starts]
    baseline = [(*row, point) for row, point in zip(starts, points, strict=True)]
    aligned = [r for r in baseline if r[2] in (0, r[0][2])]
    correct = sum(signed_margin(logits, case) > 0 for case, _, _, logits in aligned)
    result = {"box_count": len(starts), "aligned_hits_of_16": correct,
              "center_floor_pow2": [dyadic(cross_floor(baseline, Q(0), h)) for h in HORIZONS],
              "all_sign_pairs_coincide_at_d_flip": all(
                  all((a.v.lo > 0 and b.v.lo > 0) or (a.v.hi < 0 and b.v.hi < 0)
                      for a, b in zip(x[3], y[3], strict=True))
                  for x, y in combinations(aligned, 2) if x[0][:3] == y[0][:3])}
    pairs = [(x[3], y[3]) for x, y in combinations(aligned, 2) if x[0][:3] == y[0][:3]]
    if len(pairs) != 8:
        raise ArithmeticError("missing matched pair")
    result["d_pairs_separated_of_8"] = {
        str(b): sum(rounded_code(x, b) != rounded_code(y, b) for x, y in pairs)
        for b in (4, 8, 12, 16)}
    result["d_pairs_separated_of_8"]["real"] = sum(output_gap(x, y, 4) > 0 for x, y in pairs)
    if arm != "cache":
        opposite = [r for r in baseline if r[2] == -r[0][2]]
        # Require separation to be validated by the intervals, including signs.
        result["prompt_flip_ever_changes_sign_of_16"] = sum(
            any((a.v.lo > 0 and b.v.hi < 0) or (b.v.lo > 0 and a.v.hi < 0)
                for a, b in zip(x[3], y[3], strict=True))
            for x, y in zip(aligned, opposite, strict=True))
        result["prompt_changed_logits_of_16"] = sum(
            output_gap(x[3], y[3], 4) > 0 for x, y in zip(aligned, opposite, strict=True))
    if arm == "prompt":
        # No term in the recurrence consults cached k or v. Verify two distinct
        # center states with the same live h and external p as an exact control.
        if not any(x[:2] == y[:2] and x != y and p == q for _, x, p, _ in baseline
                   for _, y, q, _ in baseline):
            raise ArithmeticError("missing prompt-only witness")
        if any(d != I.point(0) for ys in points for y in ys for d in y.d[2:]):
            raise ArithmeticError("unexpected cache sensitivity")
        result["whole_domain"] = "exact_zero_unused_cache"
        return result

    inverses = [proposals(values) for values in points]
    result["uniform_error_screen_at_2^-30"] = error_screen(baseline, inverses)
    result["gain_upper_units_1e-15"] = [
        ceiling15(min(upper(v, inv, h) for v, inv in zip(points, inverses, strict=True)))
        for h in HORIZONS]
    panel = []
    for bits in radius_bits:
        rad = Q(1, 1 << bits)
        rows = [(case, z, p, trace(t, z, arm, p, rad)) for case, z, p in starts]
        item = {"radius_bits": bits,
                "aligned_sign_boxes_of_16": sum(signed_margin(ys, x) > 0
                    for x, _, p, ys in rows if p in (0, x[2]))}
        for h in HORIZONS:
            within = [local(row[3], proposals_i, h)
                      for row, proposals_i in zip(rows, inverses, strict=True)]
            between = cross_floor(rows, rad, h)
            item[str(h)] = {"boxes_with_positive_floor": sum(v > 0 for v in within),
                            "within_pow2": dyadic(min(within)), "between_pow2": dyadic(between),
                            "union_pow2": dyadic(min(min(within), between))}
        panel.append(item)
    result["radii"] = panel
    return result
