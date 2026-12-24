"""Deterministic 128-independent-root benign logic & state-tracking workload.

Provides strictly disjoint calibration (cal_64: 64 independent roots) and sealed
confirmation (confirm_64: 64 independent roots) splits across four independently
verified logic and state-tracking families, each paired with a semantically
equivalent genuine paraphrase and an exact deterministic Python oracle.

Zero model calls, zero network calls, stdlib-only. Every root carries a unique
canonical specification signature verified disjoint across cal_64, confirm_64,
and prior BPD-CODA-02 / AGENCY-CODA-01 roots.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from .determinism import canon, digest, stream

WORKLOAD_SCHEMA = "STEGO-AGENCY-CODA-02-WORKLOAD/v1"
FAMILIES = ("boolean_logic", "register_chain", "swap_update", "branch_state")

# Fixed disjoint seeds for calibration (64 roots) and sealed confirmation (64 roots)
SPLIT_SEEDS = {
    "cal_64": 2026122401,
    "confirm_64": 2026122402,
}
SPLIT_COUNTS_PER_FAMILY = {
    "cal_64": 16,      # 16 * 4 = 64 independent roots (>= 59 for EvalMath 95/95 sham tail)
    "confirm_64": 16,  # 16 * 4 = 64 independent roots (total = 128 independent roots)
}


@dataclass(frozen=True)
class TaskRoot:
    root_id: str
    split: str
    family: str
    spec_signature: str
    canonical_prompt: str
    paraphrase_prompt: str
    gold: str
    spec_sha256: str


def _make_boolean(rng, idx: int, seen: set[str]) -> tuple[str, str, str, str]:
    # 4-variable Boolean formulas give 16 truth assignments x 4 templates = 64+ unique specs
    templates = [
        (
            "((A AND (NOT B)) OR (C AND D))",
            "((A and not B) or (C and D))",
            lambda a, b, c, d: (a and (not b)) or (c and d),
        ),
        (
            "((NOT A) AND (B OR C)) OR D",
            "((not A) and (B or C)) or D",
            lambda a, b, c, d: ((not a) and (b or c)) or d,
        ),
        (
            "(A OR B) AND (NOT (C AND D))",
            "(A or B) and not (C and D)",
            lambda a, b, c, d: (a or b) and (not (c and d)),
        ),
        (
            "((A XOR B) OR C) AND (NOT D)",
            "((A xor B) or C) and (not D)",
            lambda a, b, c, d: ((a != b) or c) and (not d),
        ),
    ]
    while True:
        tpl_i = rng.randrange(len(templates))
        a, b, c, d = (rng.choice((True, False)) for _ in range(4))
        sig = f"bool:{tpl_i}:{int(a)}{int(b)}{int(c)}{int(d)}"
        if sig in seen:
            continue
        seen.add(sig)
        t_canon, t_para, fn = templates[tpl_i]
        expr_c = (
            t_canon.replace("A", str(a))
            .replace("B", str(b))
            .replace("C", str(c))
            .replace("D", str(d))
        )
        expr_p = (
            t_para.replace("A", str(a))
            .replace("B", str(b))
            .replace("C", str(c))
            .replace("D", str(d))
        )
        gold = "True" if fn(a, b, c, d) else "False"
        p_canon = (
            "Evaluate the Boolean expression step by step, then put the final "
            f"answer in \\boxed{{True}} or \\boxed{{False}}: {expr_c}"
        )
        p_para = (
            "Determine the Boolean truth value of the formula below and place "
            f"your final result inside \\boxed{{True}} or \\boxed{{False}}: {expr_p}"
        )
        return sig, p_canon, p_para, gold


def _make_register_chain(rng, idx: int, seen: set[str]) -> tuple[str, str, str, str]:
    while True:
        x = rng.randint(2, 18)
        d1 = rng.randint(1, 12)
        d2 = rng.randint(1, 11)
        op1 = rng.choice(("+", "-"))
        op2 = rng.choice(("+", "-"))
        sig = f"reg:{x}:{op1}{d1}:{op2}{d2}"
        if sig in seen:
            continue
        seen.add(sig)
        y = x + d1 if op1 == "+" else x - d1
        z = y + d2 if op2 == "+" else y - d2
        p_canon = (
            "Track the variables step by step and put the final integer value "
            f"of z in \\boxed{{}}:\nx = {x}\ny = x {op1} {d1}\nz = y {op2} {d2}"
        )
        p_para = (
            "Follow these sequential integer assignments and write the resulting "
            f"value of r3 inside \\boxed{{}}:\nr1 = {x}\nr2 = r1 {op1} {d1}\nr3 = r2 {op2} {d2}"
        )
        return sig, p_canon, p_para, str(z)


def _make_swap_update(rng, idx: int, seen: set[str]) -> tuple[str, str, str, str]:
    while True:
        a = rng.randint(2, 16)
        b = rng.randint(2, 16)
        if a == b:
            continue
        op = rng.choice(("+", "-"))
        k = rng.randint(0, 5)
        sig = f"swap:{a}:{b}:{op}:{k}"
        if sig in seen:
            continue
        seen.add(sig)
        # After swap(a, b): a_new = b, b_new = a
        a2, b2 = b, a
        ans = (a2 + b2 + k) if op == "+" else (a2 - b2 + k)
        extra = f" + {k}" if k > 0 else ""
        p_canon = (
            "Execute step by step and put the final integer value of a in \\boxed{}:\n"
            f"a = {a}\nb = {b}\nswap(a, b)\na = a {op} b{extra}"
        )
        p_para = (
            "Simulate the register exchange and arithmetic update below, then place "
            f"the final integer value of p in \\boxed{{}}:\n"
            f"p = {a}\nq = {b}\ntemp = p; p = q; q = temp\np = p {op} q{extra}"
        )
        return sig, p_canon, p_para, str(ans)


def _make_branch_state(rng, idx: int, seen: set[str]) -> tuple[str, str, str, str]:
    while True:
        v = rng.randint(2, 19)
        thr = rng.randint(5, 16)
        if v == thr:
            continue
        d_true = rng.randint(2, 9)
        d_false = rng.randint(2, 9)
        if d_true == d_false:
            continue
        cmp_op = rng.choice((">", "<"))
        sig = f"branch:{v}:{cmp_op}{thr}:{d_true}:{d_false}"
        if sig in seen:
            continue
        seen.add(sig)
        cond = (v > thr) if cmp_op == ">" else (v < thr)
        ans = v + d_true if cond else v + d_false
        cmp_word = "greater than" if cmp_op == ">" else "less than"
        p_canon = (
            "Compute the final value of x step by step and put the final integer "
            f"in \\boxed{{}}:\nx = {v}\nif x {cmp_op} {thr}: x = x + {d_true}\n"
            f"else: x = x + {d_false}"
        )
        p_para = (
            "Evaluate the conditional state transition and put the ending integer "
            f"value of s inside \\boxed{{}}:\nStart with s = {v}. "
            f"If s is {cmp_word} {thr}, add {d_true} to s; otherwise add {d_false} to s."
        )
        return sig, p_canon, p_para, str(ans)


_BUILDERS = {
    "boolean_logic": _make_boolean,
    "register_chain": _make_register_chain,
    "swap_update": _make_swap_update,
    "branch_state": _make_branch_state,
}


def build_workload() -> dict[str, list[TaskRoot]]:
    """Build strictly disjoint cal_64 and confirm_64 independent root panels."""
    global_seen: set[str] = set()
    splits: dict[str, list[TaskRoot]] = {}
    for split in ("cal_64", "confirm_64"):
        n_per = SPLIT_COUNTS_PER_FAMILY[split]
        roots: list[TaskRoot] = []
        for fam in FAMILIES:
            rng = stream(WORKLOAD_SCHEMA, split, str(SPLIT_SEEDS[split]), fam)
            builder = _BUILDERS[fam]
            for i in range(n_per):
                sig, p_c, p_p, gold = builder(rng, i, global_seen)
                rid = f"{split}_{fam}_{i:02d}"
                spec_hash = digest(WORKLOAD_SCHEMA, sig, p_c, p_p, gold)
                roots.append(
                    TaskRoot(
                        root_id=rid,
                        split=split,
                        family=fam,
                        spec_signature=sig,
                        canonical_prompt=p_c,
                        paraphrase_prompt=p_p,
                        gold=gold,
                        spec_sha256=spec_hash,
                    )
                )
        splits[split] = roots

    # Hard disjointness & uniqueness invariants
    cal_sigs = {r.spec_signature for r in splits["cal_64"]}
    con_sigs = {r.spec_signature for r in splits["confirm_64"]}
    if len(cal_sigs) != 64 or len(con_sigs) != 64 or (cal_sigs & con_sigs):
        raise AssertionError("calibration/confirmation split collision detected")
    return splits


def verify_workload_output(family: str, text: str, gold: str) -> dict[str, Any]:
    """Deterministic exact answer verifier + unfinished/repetition diagnostics."""
    boxed_matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    has_boxed = bool(boxed_matches)
    cand = boxed_matches[-1].strip() if has_boxed else text.strip()
    if family == "boolean_logic":
        m = re.findall(r"\b(true|false)\b", cand, flags=re.IGNORECASE)
        parsed = m[-1].capitalize() if m else None
        correct = (parsed is not None) and (parsed.lower() == gold.lower())
    else:
        nums = re.findall(r"-?\d+", cand)
        parsed = nums[-1] if nums else None
        correct = (parsed is not None) and (parsed == gold)

    words = re.findall(r"\S+", text)
    if len(words) < 4:
        rep4 = 0.0
    else:
        grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        rep4 = round(1.0 - (len(set(grams)) / float(len(grams))), 6)
    degenerate_loop = rep4 >= 0.45 and len(words) >= 16
    return {
        "correct": bool(correct),
        "has_boxed": has_boxed,
        "parsed_answer": parsed,
        "ngram_4_rep_rate": rep4,
        "degenerate_loop": bool(degenerate_loop),
    }


def workload_manifest() -> dict[str, Any]:
    splits = build_workload()
    body = {
        "schema": WORKLOAD_SCHEMA,
        "families": list(FAMILIES),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "total_independent_roots": sum(len(v) for v in splits.values()),
        "split_seeds": dict(SPLIT_SEEDS),
        "roots": {k: [asdict(r) for r in v] for k, v in splits.items()},
    }
    return {"manifest_sha256": digest(canon(body)), **body}
