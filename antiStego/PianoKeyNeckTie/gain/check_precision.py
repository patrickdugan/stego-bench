"""Optional numerical cross-check. Run python3 -B check_precision.py with mpmath.

Use direct exponentials and complex-step derivatives, independent of the
interval arithmetic. Each context is checked at its center and one corner of
a selected box. These point samples cannot certify unsampled points.
"""

from fractions import Fraction
from itertools import product

import mpmath as mp

import model

DIGITS = 90
STEP = "1e-40"
TOLERANCE_TICKS = "1e-40"
RADII_BITS = (10, 22, 34)
SLOTS = {"cache": (0, 1), "both": (0, 1, 2), "prompt": (0, 2)}


def convert(x):
    if isinstance(x, tuple):
        return tuple(convert(y) for y in x)
    return mp.mpf(x.numerator) / x.denominator


def reference(t, z, arm, prompt):
    h0, h1, k, v = z
    logits = [h0*t["r"][0] + h1*t["r"][1] + t["rb"][0]]
    for _ in range(4):
        query = h0*t["q"][0] + h1*t["q"][1] + t["qb"][0]
        keys = (h0*t["k"][0] + h1*t["k"][1], k, prompt*t["k"][0])
        vals = (h0*t["v"][0] + h1*t["v"][1], v, prompt*t["v"][0])
        weights = {i: mp.exp(query*keys[i]) for i in SLOTS[arm]}
        ctx = sum(w*vals[i] for i, w in weights.items()) / sum(weights.values())
        a = h0 + ctx*t["o"][0]
        b = h1 + ctx*t["o"][1]
        ff = [mp.tanh(a*t["w"][0][j] + b*t["w"][1][j] + t["b"][j])
              for j in range(6)]
        h0 = a + sum(ff[j]*t["u"][j][0] for j in range(6)) + t["d"][0]
        h1 = b + sum(ff[j]*t["u"][j][1] for j in range(6)) + t["d"][1]
        logits.append(h0*t["r"][0] + h1*t["r"][1] + t["rb"][0])
    return logits


def columns(t, x, arm, prompt):
    # This recurrence uses only analytic functions near each real sample.
    # Im f(x+i*h*e_j) / h approximates partial_j f(x) with error O(h^2).
    step = mp.mpf(STEP)
    yield reference(t, x, arm, prompt)
    for j in range(4):
        shifted = list(x)
        shifted[j] += mp.j * step
        yield [mp.im(y)/step for y in reference(t, shifted, arm, prompt)]


def contexts(t, arm):
    prompts = (0,) if arm == "cache" else (-1, 1)
    expected = []
    for case in product((-1, 1), repeat=4):
        a, b, c, d = case
        k = c*t["k"][0] + d*t["k"][1]
        v = c*t["v"][0] + d*t["v"][1]
        expected.extend((case, (a, b, k, v), p) for p in prompts)
    if expected != model.roster(t, arm):
        raise ArithmeticError(f"unexpected roster for {arm}")
    return expected


def main():
    tol = mp.mpf(TOLERANCE_TICKS)
    worst = mp.mpf(0)
    samples = comparisons = 0
    for index, t in enumerate(model.models()):
        ref = {name: convert(value) for name, value in t.items()}
        for arm in SLOTS:
            for i, (case, center, p) in enumerate(contexts(t, arm)):
                bits = RADII_BITS[i % len(RADII_BITS)]
                for rad in (Fraction(0), Fraction(1, 1 << bits)):
                    x = tuple(convert(a - rad if (i >> j) & 1 else a + rad)
                              for j, a in enumerate(center))
                    bounds = model.trace(t, center, arm, p, rad)
                    rows = zip(*columns(ref, x, arm, p), strict=True)
                    for visit, (bound, row) in enumerate(zip(bounds, rows, strict=True)):
                        boxes = (bound.v, *bound.d)
                        for col, (box, y) in enumerate(zip(boxes, row, strict=True)):
                            val = y * model.S
                            gap = max(box.lo - val, val - box.hi)
                            if not mp.isfinite(val) or gap >= tol:
                                where = (index, arm, case, p, rad, visit, col)
                                raise ArithmeticError(f"{where}: excess {gap} ticks")
                            worst = max(worst, gap)
                            comparisons += 1
                    samples += 1
    print(f"mpmath {mp.__version__}, {DIGITS} digits, {samples} samples, "
          f"{comparisons} comparisons, max excess {mp.nstr(worst, 6)} ticks "
          f"(tolerance {TOLERANCE_TICKS})")


if __name__ == "__main__":
    with mp.workdps(DIGITS):
        main()
