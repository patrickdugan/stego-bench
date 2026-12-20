"""Outward enclosures of the pinned, real-valued attention recurrence."""

import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

from intervals import D, I, S

SHAPES = {"q": (2,), "qb": (1,), "k": (2,), "v": (2,), "o": (2,),
          "w": (2, 6), "b": (6,), "u": (6, 2), "d": (2,), "r": (2,), "rb": (1,)}
ARMS = ("cache", "both", "prompt")
CASES = tuple(product((-1, 1), repeat=4))


def unpack(values, shape):
    if not shape:
        if type(values) is not int:
            raise TypeError("non-integer coefficient")
        return Q(values, 4096)
    if not isinstance(values, list) or len(values) != shape[0]:
        raise ValueError("checkpoint shape")
    return tuple(unpack(x, shape[1:]) for x in values)


def models(path=Path(__file__).with_name("models.json")):
    bank = json.loads(path.read_bytes())
    if bank["denominator"] != 4096 or len(bank["models"]) != 4:
        raise ValueError("checkpoint contract")
    for t in bank["models"]:
        if set(t) != set(SHAPES):
            raise ValueError("unexpected parameter names")
        yield {k: unpack(t[k], shape) for k, shape in SHAPES.items()}


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def center(t, case):
    a, b, c, d = case
    return (Q(a), Q(b), dot(t["k"], (c, d)), dot(t["v"], (c, d)))


def weight(scores, i):
    # Bound p_i = 1 / (1 + sum_{j!=i} exp(score_j - score_i)).
    # For x > 72 the exponential alone exceeds S. Rounding the reciprocal
    # down then gives 0. Capping x only in the lower denominator bound is safe.
    gaps = [s - scores[i] for j, s in enumerate(scores) if j != i]
    cap = 72*S
    terms = [I(min(gap.lo, cap), min(gap.hi, cap)).exp() for gap in gaps]
    p = (1 + sum(terms)).reciprocal()
    return I(0 if any(g.hi > cap for g in gaps) else p.lo, min(S, p.hi))


def attention(scores, values):
    dual = isinstance(scores[0], D)
    logits = [s.v for s in scores] if dual else scores
    probs = [weight(logits, i) for i in range(len(scores))]
    vals = [v.v if isinstance(v, D) else v for v in values]
    mass = dot(vals, probs)
    y = I(max(mass.lo, min(v.lo for v in vals)), min(mass.hi, max(v.hi for v in vals)))
    if not dual:
        return y
    # d(sum p_i v_i) = sum p_i (dv_i + (v_i-y) ds_i)
    dv = [v if isinstance(v, D) else D.const(v, 4) for v in values]
    return D(y, tuple(sum(p*(v.d[j] + (v.v-y)*s.d[j])
                          for p, v, s in zip(probs, dv, scores, strict=True)) for j in range(4)))


def step(t, h, k, v, prompt, arm):
    """Query reads itself, an optional frozen K/V pair, and/or a fresh token."""
    if arm not in ARMS or (prompt not in (-1, 1) and arm != "cache"):
        raise ValueError("input contract")
    q = dot(h, t["q"]) + t["qb"][0]
    slots = [(dot(h, t["k"]), dot(h, t["v"]))]
    if arm != "prompt":
        slots.append((k, v))
    if arm != "cache":
        slots.append((I.point(prompt * t["k"][0]), I.point(prompt * t["v"][0])))
    scores = [q * key for key, _ in slots]
    context = attention(scores, [value for _, value in slots])
    s = [x + context*y for x, y in zip(h, t["o"], strict=True)]
    hidden = [(dot(s, row) + b).tanh() for row, b in
              zip(zip(*t["w"], strict=True), t["b"], strict=True)]
    return tuple(x + dot(hidden, row) + b for x, row, b in
                 zip(s, zip(*t["u"], strict=True), t["d"], strict=True))


def tighten(x, at_center, radius):
    """Mean-value enclosure from the *initial* box, intersected with direct AD."""
    spread = sum(max(-e.lo, e.hi) for e in x.d) * radius
    ceil_ticks = -(-spread.numerator // spread.denominator)
    span = I(max(x.v.lo, at_center.lo-ceil_ticks), min(x.v.hi, at_center.hi+ceil_ticks))
    return D(span, x.d)


def trace(t, z, arm, prompt, radius=Q(0), horizon=4):
    """Value and full four-coordinate Jacobian enclosures at each visit."""
    if not isinstance(radius, Q) or radius < 0 or len(z) != 4 or horizon < 0:
        raise ValueError("box contract")
    h0 = tuple(I.point(x) for x in z[:2])
    k0, v0 = I.point(z[2]), I.point(z[3])
    x = tuple(D.var(I.hull(c-radius, c+radius), j, 4) for j, c in enumerate(z))
    h, k, v = x[:2], x[2], x[3]
    result = []
    for i in range(horizon+1):
        a = dot(h, t["r"]) + t["rb"][0]
        anchor = dot(h0, t["r"]) + t["rb"][0]
        result.append(tighten(a, anchor, radius))
        if i < horizon:
            h0 = step(t, h0, k0, v0, prompt, arm)
            out = step(t, h, k, v, prompt, arm)
            h = tuple(tighten(o, c, radius) for o, c in zip(out, h0, strict=True))
    return tuple(result)


def roster(t, arm):
    if arm not in ARMS:
        raise ValueError("unknown source mask")
    return [(case, center(t, case), p) for case in CASES
            for p in ((0,) if arm == "cache" else (-1, 1))]


def signed_margin(values, case):
    a, b, c, _ = case
    expected = (a, b, c, c, c)
    return Q(min(x.v.lo if y == 1 else -x.v.hi
                 for x, y in zip(values, expected, strict=True)), S)
