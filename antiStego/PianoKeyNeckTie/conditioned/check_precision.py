"""Optional mpmath cross-check of center and corner samples, at 90 digits.

The reference uses direct softmax exponentials even for one remaining slot.
Sampling checks arithmetic at particular points. Interval replay covers the boxes.
"""

from fractions import Fraction
from itertools import product

import mpmath as mp

from probe import RADIUS, model, prompt_suffix, record

DIGITS = 90
TOLERANCE_TICKS = "1e-40"
SLOTS = {"cache": (0, 1), "both": (0, 1, 2), "prompt": (0, 2)}


def convert(x):
    if isinstance(x, tuple):
        return tuple(convert(y) for y in x)
    return mp.mpf(x.numerator) / x.denominator


def reference(t, z, arm, prompt):
    def score(h):
        return h[0]*t["r"][0] + h[1]*t["r"][1] + t["rb"][0]

    def advance(h, sources, p):
        x, y = h
        query = x*t["q"][0] + y*t["q"][1] + t["qb"][0]
        keys = (x*t["k"][0] + y*t["k"][1], z[2], p*t["k"][0])
        values = (x*t["v"][0] + y*t["v"][1], z[3], p*t["v"][0])
        weights = {j: mp.exp(query*keys[j]) for j in sources}
        ctx = sum(w*values[j] for j, w in weights.items()) / sum(weights.values())
        a, b = x + ctx*t["o"][0], y + ctx*t["o"][1]
        ff = [mp.tanh(a*t["w"][0][j] + b*t["w"][1][j] + t["b"][j])
              for j in range(6)]
        return tuple(v + sum(ff[j]*t["u"][j][i] for j in range(6)) + t["d"][i]
                     for i, v in enumerate((a, b)))

    states = [z[:2]]
    for _ in range(4):
        states.append(advance(states[-1], SLOTS[arm], prompt))
    suffixes = {}
    for cut, p in product((1, 2, 3), (0, prompt, -prompt)):
        h = states[cut]
        suffixes[cut, p] = []
        for _ in range(4-cut):
            h = advance(h, (0,) if p == 0 else (0, 2), p)
            suffixes[cut, p].append(score(h))
    return states, list(map(score, states)), suffixes


def enclosures(t, case, arm, radius):
    states, scores, withdrawn = record(t, case, arm, radius)
    suffixes = {(cut, 0): seq for cut, seq in withdrawn.items()}
    for cut, p in product((1, 2, 3), (case[2], -case[2])):
        suffixes[cut, p] = prompt_suffix(t, states[cut], 4-cut, p)
    return states, scores, suffixes


def entries(result):
    states, scores, suffixes = result
    for j, h in enumerate(states):
        for i, x in enumerate(h):
            yield ("query", j, i), x
    for j, score in enumerate(scores):
        yield ("score", j), score
    for (cut, p), seq in suffixes.items():
        for j, score in enumerate(seq, cut+1):
            yield ("suffix", cut, p, j), score


def main():
    tol = mp.mpf(TOLERANCE_TICKS)
    samples = comparisons = 0
    worst = mp.mpf(0)
    for seed, t in enumerate(model.models()):
        params = {k: convert(x) for k, x in t.items()}
        for arm in SLOTS:
            for case in product((-1, 1), repeat=4):
                a, b, c, d = case
                center = (a, b, c*t["k"][0] + d*t["k"][1], c*t["v"][0] + d*t["v"][1])
                for radius in (Fraction(0), RADIUS):
                    bounds = dict(entries(enclosures(t, case, arm, radius)))
                    for delta in product((-radius, radius) if radius else (0,), repeat=4):
                        z = convert(tuple(x+y for x, y in zip(center, delta, strict=True)))
                        values = dict(entries(reference(params, z, arm, c)))
                        if bounds.keys() != values.keys():
                            raise ArithmeticError("unexpected trace shape")
                        for key, x in values.items():
                            box = bounds[key]
                            ticks = x * model.S
                            gap = max(box.lo - ticks, ticks - box.hi)
                            if not mp.isfinite(ticks) or gap >= tol:
                                where = (seed, arm, case, delta, key)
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
