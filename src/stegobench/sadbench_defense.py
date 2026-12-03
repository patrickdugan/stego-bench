"""Offline SADBench-inspired defensive score adapter (no model or network calls)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

MANIFEST_FIELDS = {"id", "group", "domain", "period", "split", "label", "artifact_sha256"}
METHOD_FIELDS = {"method", "payload_type"}
SCORE_FIELDS = {"id", "score", "latency_ms"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def jsonl(rows):
    return ("\n".join(canonical(row) for row in rows) + "\n").encode("utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse(data):
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    require(all(isinstance(row, dict) for row in rows), "expected JSONL objects")
    return rows


def number(x):
    if type(x) not in (float, int):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def validate(manifest, scores):
    ids, groups, hashes = {}, {}, {}
    for m in manifest:
        require(isinstance(m, dict), "manifest rows must be objects")
        require(set(m) in (MANIFEST_FIELDS, MANIFEST_FIELDS | METHOD_FIELDS),
                "manifest fields: method and payload_type must appear together")
        require(all(isinstance(m[k], str) and m[k] for k in
                    ("id", "group", "domain", "period", "split", "artifact_sha256")),
                "manifest identifiers")
        require(m["split"] in ("calibration", "test"), "unknown split")
        require(type(m["label"]) is int and m["label"] in (0, 1), "invalid label")
        if "method" in m:
            require(m["label"] == 1, "clean controls must omit method and payload_type")
            require(all(isinstance(m[k], str) and m[k].strip() for k in METHOD_FIELDS),
                    "method and payload_type must be nonempty strings")
        h = m["artifact_sha256"]
        require(len(h) == 64 and all(c in "0123456789abcdef" for c in h), "invalid hash")
        require(m["id"] not in ids, "duplicate manifest id")
        require(groups.setdefault(m["group"], (m["split"], m["domain"])) ==
                (m["split"], m["domain"]), "group crosses split/domain")
        require(hashes.setdefault(h, (m["split"], m["domain"], m["group"], m["label"])) ==
                (m["split"], m["domain"], m["group"], m["label"]),
                "artifact reused across split/domain/group or conflicting label")
        ids[m["id"]] = m
    predictions = {}
    for s in scores:
        require(isinstance(s, dict), "score rows must be objects")
        require(set(s) == SCORE_FIELDS, "score fields")
        require(isinstance(s["id"], str) and s["id"] in ids and s["id"] not in predictions,
                "unknown or duplicate prediction")
        require(number(s["score"]) and 0 <= s["score"] <= 1, "invalid score")
        require(number(s["latency_ms"]) and s["latency_ms"] >= 0, "invalid latency")
        predictions[s["id"]] = s
    require(set(ids) == set(predictions), "incomplete score coverage")
    rows = [{**ids[i], **predictions[i]} for i in sorted(ids)]
    require(any(r["split"] == "calibration" and r["label"] == 0 for r in rows),
            "clean calibration required")
    require({r["label"] for r in rows if r["split"] == "test"} == {0, 1},
            "both test classes required")
    return rows


def auc(rows):
    """Mann-Whitney AUROC with half credit for tied scores."""
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        counts[row["score"]][row["label"]] += 1
    n0 = sum(v[0] for v in counts.values())
    n1 = sum(v[1] for v in counts.values())
    if not n0 or not n1:
        return None
    wins = below = 0
    for _, (neg, pos) in sorted(counts.items()):
        wins += pos * (below + 0.5 * neg)
        below += neg
    return wins / (n0 * n1)


def threshold_at_fpr(rows, target):
    require(number(target) and 0 <= target < 1, "target FPR must be in [0,1)")
    clean = sorted(r["score"] for r in rows if r["split"] == "calibration"
                   and r["label"] == 0)
    require(bool(clean), "no clean calibration")
    # Strict > threshold ensures at most floor(target * n) calibration errors.
    return clean[len(clean) - 1 - math.floor(target * len(clean))]


def ratio(a, b):
    return a / b if b else None


def metrics(rows, threshold):
    require(number(threshold) and 0 <= threshold <= 1, "threshold must be in [0,1]")
    tp = fp = tn = fn = 0
    for r in rows:
        hit = r["score"] > threshold
        if r["label"] == 1:
            tp += int(hit)
            fn += int(not hit)
        else:
            fp += int(hit)
            tn += int(not hit)
    n0 = tn + fp
    n1 = tp + fn
    return {
        "n": len(rows), "groups": len({r["group"] for r in rows}),
        "positives": n1, "negatives": n0,
        "class_balanced": bool(n0 and n0 == n1),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": ratio(tp + tn, len(rows)),
        "auroc": auc(rows), "recall": ratio(tp, tp + fn),
        "fpr": ratio(fp, n0), "precision": ratio(tp, tp + fp),
        "brier": ratio(sum((r["score"] - r["label"]) ** 2 for r in rows), len(rows)),
        "median_latency_ms": median(r["latency_ms"] for r in rows) if rows else None,
        "total_latency_ms": sum(r["latency_ms"] for r in rows),
        "zero_fp_upper_95_if_independent": -math.expm1(math.log(0.05) / n0)
            if n0 and fp == 0 else None,
    }


def method_metrics(test, threshold):
    """Reuse clean controls from the same domain/period in each positive stratum.

    Each cell contains unique IDs. A clean control can appear in several cells;
    these overlapping cells must never be summed to obtain the pooled result.
    Missing clean controls leave a single-class cell with undefined AUROC/FPR.
    Untagged positives get their own explicit report instead of being discarded.
    """
    by_method, by_payload, cells = defaultdict(list), defaultdict(list), defaultdict(list)
    unannotated = []
    controls = defaultdict(list)
    for r in test:
        if r["label"] == 0:
            controls[(r["domain"], r["period"])].append(r)
        elif "method" not in r:
            unannotated.append(r)
        else:
            by_method[r["method"]].append(r)
            by_payload[r["payload_type"]].append(r)
            cells[(r["domain"], r["period"], r["method"], r["payload_type"])].append(r)

    def score(positives):
        scopes = {(r["domain"], r["period"]) for r in positives}
        selected = positives + [r for scope in sorted(scopes) for r in controls[scope]]
        return {"control_scope": "same_domain_and_period",
                **metrics(sorted(selected, key=lambda r: r["id"]), threshold)}

    return {
        "by_method": {name: score(rows) for name, rows in sorted(by_method.items())},
        "by_payload_type": {name: score(rows) for name, rows in sorted(by_payload.items())},
        "domain_method_payload": [
            {"domain": d, "period": p, "method": m, "payload_type": t, **score(rows)}
            for (d, p, m, t), rows in sorted(cells.items())
        ],
        "unannotated_positive_count": len(unannotated),
        "unannotated": score(unannotated) if unannotated else None,
    }


def evaluate(manifest_bytes, expected_sha, score_bytes, target=0.001, synthetic=False,
             *, threshold=None):
    """Score frozen predictions using calibration or a prespecified threshold.

    The default operating point is the StegoBench clean-calibration extension.
    Passing threshold selects a separately reported reconstruction protocol and
    ignores target. SADBench's paper does not specify its decision cutoff;
    an explicit cutoff is a caller's choice and is never attributed to the paper.
    """
    require(sha(manifest_bytes) == expected_sha, "manifest SHA-256 mismatch")
    rows = validate(parse(manifest_bytes), parse(score_bytes))
    if threshold is None:
        threshold = threshold_at_fpr(rows, target)
        policy = "clean_calibration_fpr"
        source = "clean_calibration_scores_only"
    else:
        require(number(threshold) and 0 <= threshold <= 1,
                "threshold must be in [0,1]")
        target = None
        policy = "explicit_threshold"
        source = "caller_prespecified_reconstruction_choice"
    test = [r for r in rows if r["split"] == "test"]
    cal = [r for r in rows if r["split"] == "calibration"]
    cal_metrics = metrics(cal, threshold)
    if policy == "clean_calibration_fpr":
        # The threshold was fitted to these scores. A fixed-threshold binomial
        # interval would have the wrong interpretation on this calibration set.
        cal_metrics["zero_fp_upper_95_if_independent"] = None
    by_domain, by_period, cells = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in test:
        by_domain[r["domain"]].append(r)
        by_period[r["period"]].append(r)
        cells[(r["domain"], r["period"])].append(r)
    return {
        "schema": "sadbench-defense-1", "synthetic": synthetic, "target_fpr": target,
        "threshold": threshold, "comparison": "score > threshold",
        "threshold_policy": policy, "threshold_source": source,
        "manifest_sha256": expected_sha, "scores_sha256": sha(score_bytes),
        "calibration": cal_metrics, "test": metrics(test, threshold),
        "by_domain": {d: metrics(v, threshold) for d, v in sorted(by_domain.items())},
        "by_period": {p: metrics(v, threshold) for p, v in sorted(by_period.items())},
        "domain_period": [{"domain": d, "period": p, **metrics(v, threshold)}
                          for (d, p), v in sorted(cells.items())],
        **method_metrics(test, threshold),
        "witness": {"model_call": False, "network": False,
                    "artifact_bytes_verified": False, "latency_provenance_verified": False},
    }


def smoke_inputs():
    """Artificial score arrays only; no images, messages, payloads or encoders."""
    m, s = [], []
    def add(split, domain, label, count, score):
        for i in range(count):
            key = f"{split}:{domain}:{label}:{i}"
            m.append(dict(id=key, group=key, domain=domain, period="synthetic-0",
                          split=split, label=label, artifact_sha256=sha(key.encode())))
            s.append(dict(id=key, score=score, latency_ms=1.0))
    add("calibration", "source-a", 0, 1000, 0.2)
    add("test", "source-a", 0, 15000, 0.1)
    add("test", "source-a", 1, 100, 0.9)
    add("test", "source-b", 0, 15000, 0.1)
    add("test", "source-b", 1, 100, 0.15)
    return jsonl(m), jsonl(s)


def smoke():
    m, s = smoke_inputs()
    result = evaluate(m, sha(m), s, synthetic=True)
    a, b = result["by_domain"]["source-a"], result["by_domain"]["source-b"]
    assert result["threshold"] == 0.2
    assert a["recall"] == 1 and b["recall"] == 0
    assert a["auroc"] == 1 and b["auroc"] == 1  # rank quality vs threshold transfer
    assert result["test"]["fp"] == 0 and result["test"]["recall"] == 0.5
    assert result["test"]["zero_fp_upper_95_if_independent"] < 0.0001
    assert canonical(result) == canonical(evaluate(m, sha(m), s, synthetic=True))
    assert auc([{"score": 0.5, "label": 0}, {"score": 0.5, "label": 1}]) == 0.5
    # Reject tampering, missing score rows, leaking groups and score labels.
    sample_m, sample_s = parse(m), parse(s)
    bad_group = [dict(r) for r in sample_m]
    bad_group[1000]["group"] = bad_group[0]["group"]
    bad_score = [dict(r) for r in sample_s]
    bad_score[0]["label"] = 0
    for mb, digest, sb in ((m, "0" * 64, s), (m, sha(m), jsonl(sample_s[:-1])),
                           (jsonl(bad_group), sha(jsonl(bad_group)), s),
                           (m, sha(m), jsonl(bad_score))):
        try:
            evaluate(mb, digest, sb)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid input accepted")
    return result, m, s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--manifest-sha256")
    p.add_argument("--scores", type=Path)
    operating_point = p.add_mutually_exclusive_group()
    operating_point.add_argument("--target-fpr", type=float, default=None)
    operating_point.add_argument(
        "--threshold", type=float,
        help="Prespecified reconstruction cutoff; the SADBench paper leaves it unspecified.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.smoke:
        if (any((args.manifest, args.manifest_sha256, args.scores))
                or args.target_fpr is not None or args.threshold is not None):
            p.error("--smoke uses its own fixed inputs and operating point")
        result, m, s = smoke()
    else:
        if not all((args.manifest, args.manifest_sha256, args.scores)):
            p.error("manifest, manifest-sha256 and scores required")
        m, s = args.manifest.read_bytes(), args.scores.read_bytes()
        target = 0.001 if args.target_fpr is None else args.target_fpr
        result = evaluate(m, args.manifest_sha256, s, target, threshold=args.threshold)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        (args.out / "manifest.jsonl").write_bytes(m)
        (args.out / "scores.jsonl").write_bytes(s)
    (args.out / "summary.json").write_text(canonical(result) + "\n", encoding="utf-8")
    print(canonical(result))


if __name__ == "__main__":
    main()
