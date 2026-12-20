"""Joint backpropagation through four visits. Only training requires NumPy."""
import json
from itertools import product

import numpy as np

SEEDS = (0, 1, 2, 3)
SCALE = 4096
STEPS = 1200
SHAPES = {"q": (2,), "qb": (1,), "k": (2,), "v": (2,), "o": (2,),
          "w": (2, 6), "b": (6,), "u": (6, 2), "d": (2,), "r": (2,), "rb": (1,)}


def init(seed):
    rng = np.random.default_rng(seed)
    return {k: rng.normal(size=shape) * (0.25 if k == "u" else 0.45)
            for k, shape in SHAPES.items()}


def inputs():
    data = np.asarray(list(product((-1., 1.), repeat=4)) * 3)
    # Source slots for cache and prompt. Self is always visible.
    masks = np.repeat([[True, True, False], [True, True, True], [True, False, True]], 16, axis=0)
    source = np.stack([data[:, 2:], data[:, 2:] * [1, 0]], axis=1)
    return data[:, :2], source, masks, data[:, [0, 1, 2, 2, 2]]


def forward(t, h, source, masks):
    slots = np.concatenate([h[:, None, :], source], axis=1)
    q = h @ t["q"] + t["qb"]
    k = slots @ t["k"]
    v = slots @ t["v"]
    scores = np.where(masks, q[:, None] * k, -np.inf)
    a = np.exp(scores - scores.max(axis=1, keepdims=True))
    a /= a.sum(axis=1, keepdims=True)
    context = (a * v).sum(axis=1)
    s = h + context[:, None] * t["o"]
    z = np.tanh(s @ t["w"] + t["b"])
    return s + z @ t["u"] + t["d"], (h, slots, q, k, v, a, context, s, z)


def backward(t, g, dh, saved):
    h, slots, q, k, v, a, context, s, z = saved
    g["d"] += dh.sum(axis=0)
    g["u"] += z.T @ dh
    dz = (dh @ t["u"].T) * (1 - z*z)
    g["b"] += dz.sum(axis=0)
    g["w"] += s.T @ dz
    ds = dh + dz @ t["w"].T
    g["o"] += context @ ds
    dc = ds @ t["o"]
    dv = dc[:, None] * a
    da = dv * (v - context[:, None])
    dk = da * q[:, None]
    dq = (da * k).sum(axis=1)
    g["v"] += (slots * dv[:, :, None]).sum(axis=(0, 1))
    g["k"] += (slots * dk[:, :, None]).sum(axis=(0, 1))
    g["q"] += h.T @ dq
    g["qb"] += dq.sum()
    return ds + np.outer(dq, t["q"]) + np.outer(dk[:, 0], t["k"]) + np.outer(dv[:, 0], t["v"])


def loss_grad(t):
    h, source, masks, y = inputs()
    states, tapes = [h], []
    for _ in range(4):
        h, saved = forward(t, h, source, masks)
        states.append(h)
        tapes.append(saved)
    err = np.stack([h @ t["r"] + t["rb"] for h in states], axis=1) - y
    g = {key: np.zeros_like(val) for key, val in t.items()}
    dh = np.zeros_like(h)
    for visit in reversed(range(5)):
        dr = err[:, visit] / err.size
        g["r"] += states[visit].T @ dr
        g["rb"] += dr.sum()
        dh += np.outer(dr, t["r"])
        if visit:
            dh = backward(t, g, dh, tapes[visit - 1])
    return float((err*err).mean() / 2), g


def gradient_check():
    t = init(17)
    _, g = loss_grad(t)
    errors = []
    for name, param in t.items():
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + 1e-6
            plus = loss_grad(t)[0]
            param[idx] = old - 1e-6
            minus = loss_grad(t)[0]
            param[idx] = old
            errors.append(abs((plus - minus) / 2e-6 - g[name][idx]))
    return max(errors)


def fit(seed):
    t = init(seed)
    m = {k: np.zeros_like(x) for k, x in t.items()}
    v = {k: np.zeros_like(x) for k, x in t.items()}
    for step in range(1, STEPS + 1):
        loss, g = loss_grad(t)
        rate = .018 if step <= 900 else .004
        for k in t:
            m[k] = .9*m[k] + .1*g[k]
            v[k] = .999*v[k] + .001*g[k]**2
            t[k] -= rate * (m[k]/(1-.9**step)) / (np.sqrt(v[k]/(1-.999**step)) + 1e-8)
    return {k: np.rint(w*SCALE).astype(int).tolist() for k, w in t.items()}


if __name__ == "__main__":
    import sys
    max_error = gradient_check()
    print(f"maximum gradient error {max_error:.3g}", file=sys.stderr)
    if max_error > 1e-6:
        raise ArithmeticError("gradient check")
    print(json.dumps({"denominator": SCALE, "models": [fit(seed) for seed in SEEDS]},
                     sort_keys=True, indent=2))
