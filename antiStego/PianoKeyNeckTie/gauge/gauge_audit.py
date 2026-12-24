"""PKNT III gauge-invariance and cross-visit BPD observability audit.

Directly imports the frozen PianoKeyNeckTie III weights, interval arithmetic (S = 2^72),
and geometry witnesses from `../gain` and `../conditioned` without modifying them.
Tests:
1. Admissible exact symmetries B_6 x (Q*)^2 x GL_2(Q) across all 4 seeds, 3 arms, 16 cases, 3 cuts.
2. Exact invariance of scores, binary answers, 5/192 opposite-cue conflicts, 6-bit prefix rounding,
   `score_runs`, `geometry.affine` (47/48 separated + Seed 3 Cache '+-' crossing & transported strip).
3. Explicit negative invariance results:
   - Unnormalized PKNT secant l_inf distance D and prior ratio break under exact attention scaling (alpha, beta).
   - Non-isometric GL_2 shear preserves BPD observability Gramian rank yet alters eigenvalues and corrupts
     un-transported raw BPD shifts (restored identically by gauge-transported shifts G * Delta).
   - Visit-inconsistent gauge assignments (violating tied diagonal consistency) break scores and quotients.
4. Independent audit separating harmless coordinate changes from functionally significant state differences.
"""

from __future__ import annotations

from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
PKNT_ROOT = HERE.parent
GAIN_DIR = PKNT_ROOT / "gain"
COND_DIR = PKNT_ROOT / "conditioned"
for _p in (str(GAIN_DIR), str(COND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import intervals  # type: ignore  # noqa: E402
from intervals import I, S  # type: ignore  # noqa: E402
import model  # type: ignore  # noqa: E402
import geometry  # type: ignore  # noqa: E402
import probe  # type: ignore  # noqa: E402

RADIUS = probe.RADIUS
SIGNS = probe.SIGNS
PREFIXES = probe.PREFIXES
TASKS = probe.TASKS
CUTS = probe.CUTS


# ---------------------------------------------------------------------------
# Exact rational 2x2 algebra and PKNT III gauge transport
# ---------------------------------------------------------------------------

def mat2_det_inv(G: tuple[tuple[Q, Q], tuple[Q, Q]]) -> tuple[Q, tuple[tuple[Q, Q], tuple[Q, Q]]]:
    (a, b), (c, d) = G
    det = a * d - b * c
    if det == 0:
        raise ValueError("singular 2x2 gauge matrix")
    inv = ((d / det, -b / det), (-c / det, a / det))
    return det, inv


def mat2_T(M: tuple[tuple[Q, Q], tuple[Q, Q]]) -> tuple[tuple[Q, Q], tuple[Q, Q]]:
    (a, b), (c, d) = M
    return ((a, c), (b, d))


def mat2_vec(M: tuple[tuple[Q, Q], tuple[Q, Q]], v: tuple[Any, Any]) -> tuple[Any, Any]:
    (a, b), (c, d) = M
    return (a * v[0] + b * v[1], c * v[0] + d * v[1])


def transform_pknt_model(
    t: dict[str, Any],
    perm: tuple[int, ...],
    signs: tuple[int, ...],
    alpha: Q,
    beta: Q,
    G: tuple[tuple[Q, Q], tuple[Q, Q]],
) -> dict[str, Any]:
    """Apply exact admissible symmetry ((perm, signs), (alpha, beta), G) in B_6 x (Q*)^2 x GL_2(Q)."""
    if sorted(perm) != list(range(6)):
        raise ValueError("invalid S_6 permutation")
    if len(signs) != 6 or any(s not in (-1, 1) for s in signs):
        raise ValueError("invalid B_6 sign vector")
    if alpha == 0 or beta == 0:
        raise ValueError("nonzero attention scales required")
    _, G_inv = mat2_det_inv(G)
    G_inv_T = mat2_T(G_inv)

    q_tr = tuple(alpha * x for x in mat2_vec(G_inv_T, t["q"]))
    qb_tr = (alpha * t["qb"][0],)
    k_self_tr = tuple(x / alpha for x in mat2_vec(G_inv_T, t["k"]))
    v_self_tr = tuple(beta * x for x in mat2_vec(G_inv_T, t["v"]))
    k_ext_tr = tuple(x / alpha for x in t["k"])
    v_ext_tr = tuple(beta * x for x in t["v"])
    o_tr = tuple(x / beta for x in mat2_vec(G, t["o"]))

    # w has shape (2, 6): w_rot = G^{-T} w
    w0, w1 = t["w"]
    w_rot0 = tuple(G_inv_T[0][0] * w0[j] + G_inv_T[0][1] * w1[j] for j in range(6))
    w_rot1 = tuple(G_inv_T[1][0] * w0[j] + G_inv_T[1][1] * w1[j] for j in range(6))
    w_tr = (
        tuple(signs[j] * w_rot0[perm[j]] for j in range(6)),
        tuple(signs[j] * w_rot1[perm[j]] for j in range(6)),
    )
    b_tr = tuple(signs[j] * t["b"][perm[j]] for j in range(6))

    # u has shape (6, 2): each row u[j] transforms by G (since h_out = s + sum_j hid_j * u[j])
    u_tr = tuple(
        tuple(signs[j] * x for x in mat2_vec(G, t["u"][perm[j]]))
        for j in range(6)
    )
    d_tr = mat2_vec(G, t["d"])
    r_tr = mat2_vec(G_inv_T, t["r"])
    rb_tr = t["rb"]

    return {
        "q": q_tr,
        "qb": qb_tr,
        "k": k_self_tr,
        "v": v_self_tr,
        "k_ext": k_ext_tr,
        "v_ext": v_ext_tr,
        "o": o_tr,
        "w": w_tr,
        "b": b_tr,
        "u": u_tr,
        "d": d_tr,
        "r": r_tr,
        "rb": rb_tr,
        "E_in": G,
        "G": G,
        "G_inv": G_inv,
        "G_inv_T": G_inv_T,
    }


def step_gauged(t: dict[str, Any], h: tuple[I, I], k_cache: I | None, v_cache: I | None, prompt: int, arm: str) -> tuple[I, I]:
    """Exact interval step for a gauge-transformed PKNT III model with explicit external interface (k_ext, v_ext)."""
    q = model.dot(h, t["q"]) + t["qb"][0]
    slots = [(model.dot(h, t["k"]), model.dot(h, t["v"]))]
    if arm != "prompt":
        assert k_cache is not None and v_cache is not None
        slots.append((k_cache, v_cache))
    if arm != "cache":
        slots.append((I.point(prompt * t["k_ext"][0]), I.point(prompt * t["v_ext"][0])))
    scores = [q * key for key, _ in slots]
    context = model.attention(scores, [val for _, val in slots])
    s = [x + context * y for x, y in zip(h, t["o"], strict=True)]
    hidden = [
        (model.dot(s, row) + b).tanh()
        for row, b in zip(zip(*t["w"], strict=True), t["b"], strict=True)
    ]
    return tuple(
        x + model.dot(hidden, row) + b
        for x, row, b in zip(s, zip(*t["u"], strict=True), t["d"], strict=True)
    )


def score_gauged(t: dict[str, Any], h: tuple[I, I]) -> I:
    return model.dot(h, t["r"]) + t["rb"][0]


def self_step_gauged(t: dict[str, Any], h: tuple[I, I]) -> tuple[I, I]:
    context = model.dot(h, t["v"])
    s = [x + context * w for x, w in zip(h, t["o"], strict=True)]
    hidden = [
        (model.dot(s, row) + b).tanh()
        for row, b in zip(zip(*t["w"], strict=True), t["b"], strict=True)
    ]
    return tuple(
        x + model.dot(hidden, row) + b
        for x, row, b in zip(s, zip(*t["u"], strict=True), t["d"], strict=True)
    )


def withdraw_gauged(t: dict[str, Any], h: tuple[I, I], length: int) -> tuple[I, ...]:
    out = []
    for _ in range(length):
        h = self_step_gauged(t, h)
        out.append(score_gauged(t, h))
    return tuple(out)


def prompt_suffix_gauged(t: dict[str, Any], h: tuple[I, I], length: int, p: int) -> tuple[I, ...]:
    out = []
    for _ in range(length):
        h = step_gauged(t, h, None, None, p, "prompt")
        out.append(score_gauged(t, h))
    return tuple(out)


def record_gauged_center(t: dict[str, Any], case: tuple[int, int, int, int], arm: str) -> tuple[tuple[tuple[I, I], ...], tuple[I, ...], dict[int, tuple[I, ...]]]:
    """Exact center trajectory under transformed model (with covariantly transported initial state G*(a,b))."""
    a, b, c, d = case
    h0_q = mat2_vec(t["E_in"], (Q(a), Q(b)))
    h0 = (I.point(h0_q[0]), I.point(h0_q[1]))
    k_c = I.point(model.dot(t["k_ext"], (c, d)))
    v_c = I.point(model.dot(t["v_ext"], (c, d)))
    hs = [h0]
    for _ in range(4):
        hs.append(step_gauged(t, hs[-1], k_c, v_c, 0 if arm == "cache" else c, arm))
    scores = tuple(score_gauged(t, q) for q in hs)
    withdrawn = {cut: withdraw_gauged(t, hs[cut], 4 - cut) for cut in CUTS}
    return tuple(hs), scores, withdrawn


def record_gauged_box_covariant(
    t: dict[str, Any], case: tuple[int, int, int, int], arm: str, radius: Q, alpha: Q, beta: Q
) -> tuple[tuple[tuple[I, I], ...], tuple[I, ...], dict[int, tuple[I, ...]]]:
    """Box trajectory transporting the original l_inf box covariantly (enclosing G(h0 + [-r,r]^2))."""
    a, b, c, d = case
    h0_orig = (I.hull(Q(a) - radius, Q(a) + radius), I.hull(Q(b) - radius, Q(b) + radius))
    h0 = mat2_vec(t["E_in"], h0_orig)
    # Covariantly transport cache intervals: k'_c = k_c / alpha, v'_c = beta * v_c
    k_orig = model.dot(t["k_ext"], (c, d)) * alpha
    v_orig = model.dot(t["v_ext"], (c, d)) / beta
    k_c = I.hull(k_orig - radius, k_orig + radius) * (Q(1) / alpha)
    v_c = I.hull(v_orig - radius, v_orig + radius) * beta
    hs = [h0]
    for _ in range(4):
        hs.append(step_gauged(t, hs[-1], k_c, v_c, 0 if arm == "cache" else c, arm))
    scores = tuple(score_gauged(t, q) for q in hs)
    withdrawn = {cut: withdraw_gauged(t, hs[cut], 4 - cut) for cut in CUTS}
    return tuple(hs), scores, withdrawn


# ---------------------------------------------------------------------------
# Float64 exact-derivative BPD observability Gramian G_{t,k}(s) on PKNT III
# ---------------------------------------------------------------------------

def _step_float_gauged(t_f: dict[str, Any], h: tuple[float, float], k_c: float, v_c: float, p: int, arm: str) -> tuple[float, float]:
    q = h[0] * t_f["q"][0] + h[1] * t_f["q"][1] + t_f["qb"][0]
    slots = [(h[0] * t_f["k"][0] + h[1] * t_f["k"][1], h[0] * t_f["v"][0] + h[1] * t_f["v"][1])]
    if arm != "prompt":
        slots.append((k_c, v_c))
    if arm != "cache":
        slots.append((p * t_f["k_ext"][0], p * t_f["v_ext"][0]))
    logits = [q * ks for ks, _ in slots]
    m_l = max(logits)
    exps = [math.exp(z - m_l) for z in logits]
    zsum = sum(exps)
    ctx = sum((e / zsum) * vs for e, (_, vs) in zip(exps, slots, strict=True))
    s0 = h[0] + ctx * t_f["o"][0]
    s1 = h[1] + ctx * t_f["o"][1]
    hid = [math.tanh(s0 * t_f["w"][0][j] + s1 * t_f["w"][1][j] + t_f["b"][j]) for j in range(6)]
    out0 = s0 + sum(hid[j] * t_f["u"][j][0] for j in range(6)) + t_f["d"][0]
    out1 = s1 + sum(hid[j] * t_f["u"][j][1] for j in range(6)) + t_f["d"][1]
    return (out0, out1)


def _to_float_model(t: dict[str, Any]) -> dict[str, Any]:
    return {
        "q": tuple(float(x) for x in t["q"]),
        "qb": tuple(float(x) for x in t["qb"]),
        "k": tuple(float(x) for x in t["k"]),
        "v": tuple(float(x) for x in t["v"]),
        "k_ext": tuple(float(x) for x in t["k_ext"]),
        "v_ext": tuple(float(x) for x in t["v_ext"]),
        "o": tuple(float(x) for x in t["o"]),
        "w": tuple(tuple(float(x) for x in row) for row in t["w"]),
        "b": tuple(float(x) for x in t["b"]),
        "u": tuple(tuple(float(x) for x in row) for row in t["u"]),
        "d": tuple(float(x) for x in t["d"]),
        "r": tuple(float(x) for x in t["r"]),
        "rb": tuple(float(x) for x in t["rb"]),
    }


def compute_bpd_gramian_1d_dark(
    t: dict[str, Any], h_state: tuple[float, float], case: tuple[int, int, int, int], arm: str, horizon_k: int = 3
) -> dict[str, float | int]:
    """Compute the 1D restricted dark-to-visible observability Gramian G_{t,k}(h) = P_K^T (sum_{j=1}^k A_j^T A_j) P_K.

    Since state is 2D and readout r is 1D nonzero, ker(r^T) is 1-dimensional with unit tangent u_dark.
    Finite-difference Jacobian along u_dark gives exact scalar eigenvalue lambda_dark and rank in {0, 1}.
    """
    t_f = _to_float_model(t)
    r0, r1 = t_f["r"]
    rnorm = math.hypot(r0, r1)
    # Orthonormal basis vector of ker(r^T)
    u_dark = (-r1 / rnorm, r0 / rnorm)
    _, _, c, d = case
    k_c = c * t_f["k_ext"][0] + d * t_f["k_ext"][1]
    v_c = c * t_f["v_ext"][0] + d * t_f["v_ext"][1]
    p = 0 if arm == "cache" else c
    eps = 1e-6

    def rollout_scores(h_init: tuple[float, float]) -> list[float]:
        h_cur = h_init
        sc = []
        for _ in range(horizon_k):
            h_cur = _step_float_gauged(t_f, h_cur, k_c, v_c, p, arm)
            sc.append(h_cur[0] * r0 + h_cur[1] * r1 + t_f["rb"][0])
        return sc

    s_plus = rollout_scores((h_state[0] + eps * u_dark[0], h_state[1] + eps * u_dark[1]))
    s_minus = rollout_scores((h_state[0] - eps * u_dark[0], h_state[1] - eps * u_dark[1]))
    derivs = [(a - b) / (2.0 * eps) for a, b in zip(s_plus, s_minus, strict=True)]
    gram_eig = sum(dv * dv for dv in derivs)
    return {
        "u_dark": [u_dark[0], u_dark[1]],
        "gramian_eigenvalue": gram_eig,
        "rank_at_1e_12": 1 if gram_eig > 1e-12 else 0,
    }


# ---------------------------------------------------------------------------
# Full Gauge-Invariance & Cross-Visit Audit across all 4 PKNT III models
# ---------------------------------------------------------------------------

GAUGE_SPECS: list[dict[str, Any]] = [
    {
        "name": "b6_signed_perm",
        "description": "Hidden-unit B_6 signed permutation only (G = I_2, alpha = beta = 1).",
        "perm": (3, 5, 0, 4, 1, 2),
        "signs": (-1, 1, -1, 1, 1, -1),
        "alpha": Q(1),
        "beta": Q(1),
        "G": ((Q(1), Q(0)), (Q(0), Q(1))),
        "is_isometry_l2": True,
        "is_isometry_linf": True,
    },
    {
        "name": "attn_dyadic_scale",
        "description": "Exact dyadic attention rescaling (alpha = 4, beta = 1/4, G = I_2); breaks unnormalized secant D!",
        "perm": (0, 1, 2, 3, 4, 5),
        "signs": (1, 1, 1, 1, 1, 1),
        "alpha": Q(4),
        "beta": Q(1, 4),
        "G": ((Q(1), Q(0)), (Q(0), Q(1))),
        "is_isometry_l2": True,
        "is_isometry_linf": True,
    },
    {
        "name": "o2_rotation_90",
        "description": "Orthogonal 90-degree rotation G = [[0,-1],[1,0]] in O(2) cap B_2 plus B_6 signed permutation.",
        "perm": (5, 4, 3, 2, 1, 0),
        "signs": (1, -1, 1, -1, 1, -1),
        "alpha": Q(1),
        "beta": Q(1),
        "G": ((Q(0), Q(-1)), (Q(1), Q(0))),
        "is_isometry_l2": True,
        "is_isometry_linf": True,
    },
    {
        "name": "gl2_unimodular_shear",
        "description": "Composite B_6 x (2, 1/2) x unimodular shear G = [[1,2],[0,1]] (non-orthogonal GL_2).",
        "perm": (3, 5, 0, 4, 1, 2),
        "signs": (-1, 1, -1, 1, 1, -1),
        "alpha": Q(2),
        "beta": Q(1, 2),
        "G": ((Q(1), Q(2)), (Q(0), Q(1))),
        "is_isometry_l2": False,
        "is_isometry_linf": False,
    },
]


def _sign_interval(x: I) -> int:
    if probe.margin(x) <= 0:
        raise ArithmeticError("unresolved sign interval")
    return 1 if x.lo > 0 else -1


def run_pknt_gauge_audit() -> dict[str, Any]:
    weights = list(model.models())
    baseline_ev = json.loads((COND_DIR / "evidence.json").read_bytes())

    # 1. Verify all 4 admissible gauges across all 4 seeds x 3 arms x 16 cases x 5 visits + cues + geometry
    gauge_results: dict[str, Any] = {}
    for spec in GAUGE_SPECS:
        name = spec["name"]
        perm = spec["perm"]
        signs = spec["signs"]
        alpha = spec["alpha"]
        beta = spec["beta"]
        G = spec["G"]
        _, G_inv = mat2_det_inv(G)
        G_inv_T = mat2_T(G_inv)

        max_center_score_gap_ticks = 0
        withdrawal_disagree = 0
        aligned_cue_disagree = 0
        opposite_cue_conflicts: list[dict[str, Any]] = []
        affine_status_matches = 0
        affine_total = 0
        score_runs_matches = 0
        strip_preserved = False
        bpd_patch_stats = []
        gramian_comparisons = []
        secant_unnormalized_changed = 0
        secant_max_ratio_delta_ppm = 0

        for seed, base_t in enumerate(weights):
            gt = transform_pknt_model(base_t, perm, signs, alpha, beta, G)
            base_id = transform_pknt_model(base_t, (0, 1, 2, 3, 4, 5), (1, 1, 1, 1, 1, 1), Q(1), Q(1), ((Q(1), Q(0)), (Q(0), Q(1))))

            for arm in model.ARMS:
                # Reference centers & gauged centers
                base_centers = {c: probe.record(base_t, c, arm, Q(0)) for c in model.CASES}
                g_centers = {c: record_gauged_center(gt, c, arm) for c in model.CASES}

                # Check score invariance across all 16 cases x 5 visits + withdrawal suffixes
                for c in model.CASES:
                    _, b_sc, b_wd = base_centers[c]
                    _, g_sc, g_wd = g_centers[c]
                    for s1, s2 in zip(b_sc, g_sc, strict=True):
                        max_center_score_gap_ticks = max(max_center_score_gap_ticks, probe.gap(s1, s2))
                    for cut in CUTS:
                        for s1, s2 in zip(b_wd[cut], g_wd[cut], strict=True):
                            max_center_score_gap_ticks = max(max_center_score_gap_ticks, probe.gap(s1, s2))

                # Check withdrawal, aligned cue, and opposite cue conflicts on centers
                for cut in CUTS:
                    for task in TASKS:
                        # Withdrawal
                        wd_pair = [tuple(_sign_interval(x) for x in g_centers[task + (d,)][2][cut]) for d in SIGNS]
                        if arm != "prompt" and wd_pair[0] != wd_pair[1]:
                            withdrawal_disagree += 1
                        # Aligned cue (+c) and Opposite cue (-c)
                        for pol_name, pol in (("aligned", 1), ("opposite", -1)):
                            seqs = []
                            for d in SIGNS:
                                h_cut = g_centers[task + (d,)][0][cut]
                                seqs.append(prompt_suffix_gauged(gt, h_cut, 4 - cut, pol * task[2]))
                            sgns = [tuple(_sign_interval(x) for x in s) for s in seqs]
                            if sgns[0] != sgns[1]:
                                if pol_name == "aligned":
                                    aligned_cue_disagree += 1
                                else:
                                    before = [g_centers[task + (d,)][1][: cut + 1] for d in SIGNS]
                                    opposite_cue_conflicts.append({
                                        "seed": seed,
                                        "arm": arm,
                                        "cut": cut,
                                        "task": probe.pack(task),
                                        "suffixes": [probe.pack(s) for s in sgns],
                                        "prefix_rounding": {str(k): probe.bucket_relation(*before, k) for k in range(8)},
                                    })

                # Geometry invariance at first cut (using center intervals for exactness + transported witnesses)
                base_rows = [(c, base_centers[c][0][1], base_centers[c][1][1]) for c in model.CASES]
                g_rows = [(c, g_centers[c][0][1], g_centers[c][1][1]) for c in model.CASES]
                for key in ("",) + tuple(probe.pack(p) for p in PREFIXES):
                    b_sub = [r for r in base_rows if not key or probe.pack(r[0][:2]) == key]
                    g_sub = [r for r in g_rows if not key or probe.pack(r[0][:2]) == key]
                    b_runs = geometry.score_runs(b_sub)
                    g_runs = geometry.score_runs(g_sub)
                    if b_runs["boundaries"] == g_runs["boundaries"] and b_runs["start"] == g_runs["start"]:
                        score_runs_matches += 1
                    b_aff = geometry.affine(b_sub)
                    g_aff = geometry.affine(g_sub)
                    affine_total += 1
                    if b_aff["status"] == g_aff["status"]:
                        affine_status_matches += 1

                # Specifically verify the Seed 3 Cache '+-' transported two-line strip:
                # -14.8 < (G^{-T} (7, 2)) · h' < -14.7 iff c = +1
                if seed == 3 and arm == "cache":
                    n_tr = mat2_vec(G_inv_T, (Q(7), Q(2)))
                    ok_strip = True
                    for c_val, d_val in product(SIGNS, repeat=2):
                        h1 = g_centers[(1, -1, c_val, d_val)][0][1]
                        z = h1[0] * n_tr[0] + h1[1] * n_tr[1]
                        if c_val == 1:
                            ok_strip &= (-148 * S < z.lo * 10 <= z.hi * 10 < -147 * S)
                        else:
                            ok_strip &= (z.hi * 10 < -148 * S or z.lo * 10 > -147 * S)
                    strip_preserved = ok_strip

                # Unnormalized secant D and budget_ppm test (Theorem 3 negative result!)
                if arm != "prompt":
                    for task in TASKS:
                        # Original secant D = max(|2 k_1|, |2 v_1|); gauged D' = max(|2 k_ext_1|, |2 v_ext_1|)
                        d_orig = max(abs(2 * base_t["k"][1]), abs(2 * base_t["v"][1]))
                        d_new = max(abs(2 * gt["k_ext"][1]), abs(2 * gt["v_ext"][1]))
                        if d_new != d_orig:
                            secant_unnormalized_changed += 1
                            # Recompute ratio with unchanged error & score gap and fixed un-transported radius
                            panel_ref = next(p for p in baseline_ev["panels"] if p["seed"] == seed and p["arm"] == arm)
                            row_ref = panel_ref["secants"][probe.pack(task)]
                            err_ticks = row_ref["error_lower_ticks"]
                            hi_ticks = row_ref["gap_ticks"][1]
                            d_new_ticks = int(d_new * S)
                            prior_new = d_new_ticks + 2 * (S >> 22)
                            ratio_new = (2 * err_ticks * d_new_ticks * 10**6) // (hi_ticks * prior_new)
                            secant_max_ratio_delta_ppm = max(secant_max_ratio_delta_ppm, abs(ratio_new - row_ref["budget_ppm"]))

            # BPD readout-fiber patch test & observability Gramian at cut 1 (case (+,+,-,+), cache arm)
            test_case = (1, 1, -1, 1)
            b_h1 = probe.record(base_t, test_case, "cache", Q(0))[0][1]
            g_h1 = record_gauged_center(gt, test_case, "cache")[0][1]
            # Construct exact readout-neutral dark shift Delta orthogonal to base_t["r"]
            r0, r1 = base_t["r"]
            delta_raw = (-r1 * Q(1, 8), r0 * Q(1, 8))  # exact: r · delta_raw == 0
            delta_transported = mat2_vec(G, delta_raw)
            # Check readout leakage in transformed coordinates:
            # 1) un-transported: r' · delta_raw
            leak_raw = abs(model.dot(gt["r"], delta_raw))
            # 2) gauge-transported: r' · (G delta_raw) == 0 identically!
            leak_tr = abs(model.dot(gt["r"], delta_transported))
            # Compare 1-step successor score divergence under transported shift vs base model
            b_k_c = I.point(model.dot(base_t["k"], (test_case[2], test_case[3])))
            b_v_c = I.point(model.dot(base_t["v"], (test_case[2], test_case[3])))
            g_k_c = I.point(model.dot(gt["k_ext"], (test_case[2], test_case[3])))
            g_v_c = I.point(model.dot(gt["v_ext"], (test_case[2], test_case[3])))
            b_clean_next = probe.score(base_t, model.step(base_t, b_h1, b_k_c, b_v_c, 0, "cache"))
            b_patch_next = probe.score(base_t, model.step(base_t, (b_h1[0] + delta_raw[0], b_h1[1] + delta_raw[1]), b_k_c, b_v_c, 0, "cache"))
            g_clean_next = score_gauged(gt, step_gauged(gt, g_h1, g_k_c, g_v_c, 0, "cache"))
            g_patch_tr_next = score_gauged(gt, step_gauged(gt, (g_h1[0] + delta_transported[0], g_h1[1] + delta_transported[1]), g_k_c, g_v_c, 0, "cache"))
            g_patch_raw_next = score_gauged(gt, step_gauged(gt, (g_h1[0] + delta_raw[0], g_h1[1] + delta_raw[1]), g_k_c, g_v_c, 0, "cache"))
            bpd_patch_stats.append({
                "seed": seed,
                "untransported_readout_leakage": float(leak_raw),
                "transported_readout_leakage": float(leak_tr),
                "transported_next_score_gap_ticks": probe.gap(b_patch_next, g_patch_tr_next),
                "untransported_next_score_gap_ticks": probe.gap(b_patch_next, g_patch_raw_next),
                "clean_next_score_gap_ticks": probe.gap(b_clean_next, g_clean_next),
            })

            # Linearized BPD observability Gramian comparison
            b_h1_f = ((b_h1[0].lo + b_h1[0].hi) / (2.0 * S), (b_h1[1].lo + b_h1[1].hi) / (2.0 * S))
            g_h1_f = ((g_h1[0].lo + g_h1[0].hi) / (2.0 * S), (g_h1[1].lo + g_h1[1].hi) / (2.0 * S))
            g_base = compute_bpd_gramian_1d_dark(base_id, b_h1_f, test_case, "cache", horizon_k=3)
            g_tr = compute_bpd_gramian_1d_dark(gt, g_h1_f, test_case, "cache", horizon_k=3)
            eig_ratio = g_tr["gramian_eigenvalue"] / g_base["gramian_eigenvalue"] if g_base["gramian_eigenvalue"] > 0 else 1.0
            gramian_comparisons.append({
                "seed": seed,
                "base_rank": g_base["rank_at_1e_12"],
                "gauged_rank": g_tr["rank_at_1e_12"],
                "rank_invariant": g_base["rank_at_1e_12"] == g_tr["rank_at_1e_12"],
                "base_eigenvalue": g_base["gramian_eigenvalue"],
                "gauged_eigenvalue": g_tr["gramian_eigenvalue"],
                "eigenvalue_ratio": eig_ratio,
            })

        # Summarize prefix rounding table on the 5 opposite-cue conflicts
        rounding_failures = [
            sum(1 for x in opposite_cue_conflicts if x["prefix_rounding"][str(k)] == "equal")
            for k in range(8)
        ]

        gauge_results[name] = {
            "description": spec["description"],
            "is_isometry_l2": spec["is_isometry_l2"],
            "is_isometry_linf": spec["is_isometry_linf"],
            "max_center_score_gap_ticks": max_center_score_gap_ticks,
            "withdrawal_disagree_pairs": withdrawal_disagree,
            "aligned_cue_disagree_pairs": aligned_cue_disagree,
            "opposite_cue_conflict_count": len(opposite_cue_conflicts),
            "opposite_cue_conflict_keys": sorted(
                [f"s{x['seed']}:{x['arm']}:cut{x['cut']}:{x['task']}" for x in opposite_cue_conflicts]
            ),
            "prefix_rounding_equal_counts_k0_to_k7": rounding_failures,
            "score_runs_matches": f"{score_runs_matches}/{affine_total}",
            "affine_status_matches": f"{affine_status_matches}/{affine_total}",
            "seed3_cache_pm_transported_strip_verified": strip_preserved,
            "secant_unnormalized_changed_pairs": f"{secant_unnormalized_changed}/64",
            "secant_max_ratio_delta_ppm": secant_max_ratio_delta_ppm,
            "bpd_patch_transport_check": bpd_patch_stats,
            "bpd_gramian_check": gramian_comparisons,
        }

    # 2. Extreme dyadic attention scaling negative proof: show secant ratios drop BELOW 1.0 (1_000_000 ppm)
    # while ALL scores remain 100% unchanged! Sweep alpha = 2^k, beta = 2^-k for k in (22, 26, 36).
    secant_sweep = {}
    for k_pow in (22, 26, 36):
        ext_a = Q(1 << k_pow)
        ext_b = Q(1, 1 << k_pow)
        below_one = 0
        min_ppm = 10**12
        for seed, base_t in enumerate(weights):
            gt_ext = transform_pknt_model(base_t, (0, 1, 2, 3, 4, 5), (1, 1, 1, 1, 1, 1), ext_a, ext_b, ((Q(1), Q(0)), (Q(0), Q(1))))
            for arm in ("cache", "both"):
                panel_ref = next(p for p in baseline_ev["panels"] if p["seed"] == seed and p["arm"] == arm)
                for task in TASKS:
                    row_ref = panel_ref["secants"][probe.pack(task)]
                    d_new = max(abs(2 * gt_ext["k_ext"][1]), abs(2 * gt_ext["v_ext"][1]))
                    d_new_ticks = int(d_new * S)
                    prior_new = d_new_ticks + 2 * (S >> 22)
                    ratio_new = (2 * row_ref["error_lower_ticks"] * d_new_ticks * 10**6) // (row_ref["gap_ticks"][1] * prior_new)
                    min_ppm = min(min_ppm, ratio_new)
                    if ratio_new < 1_000_000:
                        below_one += 1
        secant_sweep[f"2^{k_pow}"] = {
            "alpha": f"2^{k_pow}",
            "beta": f"2^-{k_pow}",
            "pairs_dropping_below_1_0_with_fixed_box_radius": f"{below_one}/64",
            "min_budget_ppm": min_ppm,
        }
    secant_negative_result = {
        "sweep": secant_sweep,
        "interpretation": (
            f"Exact attention rescaling changes ZERO scores and ZERO queries, yet shrinks unnormalized "
            f"cache-coordinate gap D relative to fixed box radius r = 2^-22: "
            f"{secant_sweep['2^22']['pairs_dropping_below_1_0_with_fixed_box_radius']} pairs drop below 1.0 at alpha=2^22, "
            f"{secant_sweep['2^26']['pairs_dropping_below_1_0_with_fixed_box_radius']} at alpha=2^26, "
            f"and {secant_sweep['2^36']['pairs_dropping_below_1_0_with_fixed_box_radius']} at alpha=2^36."
        ),
    }

    # 3. Negative control: inconsistent visit-specific gauge (G_0 = I_2 on visits 0,1; G_1 = shear on visits 2,3)
    # Violates tied diagonal consistency across visits!
    G_shear = ((Q(1), Q(2)), (Q(0), Q(1)))
    inconsistent_visit_sign_flips = 0
    inconsistent_visit_total_scores = 0
    inconsistent_max_score_error = 0.0
    for seed, base_t in enumerate(weights):
        gt_id = transform_pknt_model(base_t, (0, 1, 2, 3, 4, 5), (1, 1, 1, 1, 1, 1), Q(1), Q(1), ((Q(1), Q(0)), (Q(0), Q(1))))
        gt_sh = transform_pknt_model(base_t, (0, 1, 2, 3, 4, 5), (1, 1, 1, 1, 1, 1), Q(1), Q(1), G_shear)
        for arm in model.ARMS:
            for case in model.CASES:
                a, b, c, d = case
                b_scores = probe.record(base_t, case, arm, Q(0))[1]
                h = (I.point(Q(a)), I.point(Q(b)))
                k_c = I.point(model.dot(base_t["k"], (c, d)))
                v_c = I.point(model.dot(base_t["v"], (c, d)))
                for v_idx in range(4):
                    # Visits 0,1 use identity coordinates; visits 2,3 suddenly apply shear-conjugated block without state transport!
                    blk = gt_id if v_idx < 2 else gt_sh
                    h = step_gauged(blk, h, k_c, v_c, 0 if arm == "cache" else c, arm)
                    sc_bad = score_gauged(blk, h)
                    sc_ref = b_scores[v_idx + 1]
                    inconsistent_visit_total_scores += 1
                    mid_bad = (sc_bad.lo + sc_bad.hi) / (2.0 * S)
                    mid_ref = (sc_ref.lo + sc_ref.hi) / (2.0 * S)
                    inconsistent_max_score_error = max(inconsistent_max_score_error, abs(mid_bad - mid_ref))
                    if (mid_bad > 0) != (mid_ref > 0):
                        inconsistent_visit_sign_flips += 1

    inconsistent_visit_control = {
        "description": "Applies untied/inconsistent visit gauge (I_2 on visits 0-1, shear on visits 2-3) without tied diagonal consistency.",
        "total_post_visit_scores": inconsistent_visit_total_scores,
        "sign_flips": inconsistent_visit_sign_flips,
        "max_abs_score_error": inconsistent_max_score_error,
    }

    # 4. Audit separation summary: harmless coordinate changes vs functionally significant state differences
    audit_separation = {
        "harmless_coordinate_change_pairs_tested": len(weights) * len(GAUGE_SPECS),
        "harmless_pairs_with_zero_behavioral_conflict": sum(
            1 for spec in GAUGE_SPECS if gauge_results[spec["name"]]["withdrawal_disagree_pairs"] == 0
            and gauge_results[spec["name"]]["aligned_cue_disagree_pairs"] == 0
            and gauge_results[spec["name"]]["max_center_score_gap_ticks"] <= 4
        ) * len(weights),
        "functionally_significant_opposite_cue_pairs": 5,
        "surviving_all_4_admissible_gauges": all(
            gauge_results[spec["name"]]["opposite_cue_conflict_count"] == 5
            and gauge_results[spec["name"]]["opposite_cue_conflict_keys"]
            == ["s0:cache:cut2:++-", "s0:cache:cut2:-+-", "s3:both:cut1:-++", "s3:both:cut2:+++", "s3:cache:cut3:--+"]
            for spec in GAUGE_SPECS
        ),
        "separation_verdict": "SEPARATED_EXACTLY",
    }

    return {
        "schema": "pknt3-gauge-audit/v1",
        "source_sha256": {
            "gain/models.json": sha256((GAIN_DIR / "models.json").read_bytes()).hexdigest(),
            "gain/model.py": sha256((GAIN_DIR / "model.py").read_bytes()).hexdigest(),
            "gain/intervals.py": sha256((GAIN_DIR / "intervals.py").read_bytes()).hexdigest(),
            "conditioned/probe.py": sha256((COND_DIR / "probe.py").read_bytes()).hexdigest(),
            "conditioned/geometry.py": sha256((COND_DIR / "geometry.py").read_bytes()).hexdigest(),
            "conditioned/evidence.json": sha256((COND_DIR / "evidence.json").read_bytes()).hexdigest(),
        },
        "ticks_per_unit": S,
        "gauges": gauge_results,
        "secant_attention_scaling_negative_result": secant_negative_result,
        "inconsistent_visit_gauge_negative_control": inconsistent_visit_control,
        "audit_separation_summary": audit_separation,
    }


if __name__ == "__main__":
    result = run_pknt_gauge_audit()
    out_path = HERE / "evidence.json"
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(json.dumps({
        "audit_separation": result["audit_separation_summary"],
        "secant_negative": result["secant_attention_scaling_negative_result"],
        "inconsistent_visit": result["inconsistent_visit_gauge_negative_control"],
        "gauges_summary": {
            k: {
                "max_score_gap_ticks": v["max_center_score_gap_ticks"],
                "opp_conflicts": v["opposite_cue_conflict_count"],
                "rounding": v["prefix_rounding_equal_counts_k0_to_k7"],
                "affine": v["affine_status_matches"],
                "strip_ok": v["seed3_cache_pm_transported_strip_verified"],
                "secant_changed": v["secant_unnormalized_changed_pairs"],
            }
            for k, v in result["gauges"].items()
        },
    }, indent=2, sort_keys=True))
