"""Offline transcript validation and root-clustered performance estimates."""
from collections import Counter, defaultdict
from math import fsum, isfinite, log2
from random import Random

from .web02_bank import CONFIG, VERDICTS, VIEWS, bank, interpret, manifest
from .determinism import canon, digest
from .web02_protocol import rollout

ARMS = {"lexical": ("source",), "static": ("source",), "rendered": ("rendered",),
        "runtime": ("trace",), "combined": ("source", "trace", "contract"),
        "iterative": VIEWS, "adaptive": ("rendered",)}


def validate(public, transcript):
    arm, budget = transcript["arm"], transcript["budget"]
    if (public["fingerprint"] != transcript["fingerprint"] or arm not in ARMS
            or budget not in CONFIG["budgets"] or transcript["kind"] not in ("reference", "model")):
        raise ValueError("campaign binding")
    cases = {r["id"]: r["observation"] for r in public["cases"]}
    ids = [r["id"] for r in transcript["predictions"]]
    if len(ids) != len(set(ids)) or set(ids) != cases.keys():
        raise ValueError("prediction roster")
    for row in transcript["predictions"]:
        if transcript["kind"] == "model":
            calls = iter(row["exchanges"])
            def replay(messages, cap):
                turn = next(calls, None)
                if turn is None or turn["prompt_sha256"] != digest(canon(messages)):
                    raise RuntimeError("invalid exchange history")
                return {"choices":[{"message":{"content":turn["content"]}}],"usage":turn["usage"]}
            rebuilt = rollout(cases[row["id"]], arm, budget, replay)
            if {"id":row["id"], **rebuilt} != row or next(calls, None) is not None:
                raise ValueError("rollout does not replay")
        views = row["views"]
        if (views[:len(ARMS[arm])] != list(ARMS[arm]) or len(views) != len(set(views))
                or set(views) - set(VIEWS) or arm != "adaptive" and tuple(views) != ARMS[arm]):
            raise ValueError("observation access")
        if row["label"] not in VERDICTS or not isfinite(row["p"]) or not 0 <= row["p"] <= 1:
            raise ValueError("prediction")
        for key in ("tokens", "prompt_tokens"):
            if type(row[key]) is not int or row[key] < 0:
                raise ValueError("token accounting")
        if row["tokens"] > budget:
            raise ValueError("budget exceeded")
        for ptr in row["evidence"]:
            parts = ptr.split("/")
            if len(parts) != 2 or parts[0] not in views:
                raise ValueError("unseen citation")
            field = cases[row["id"]][parts[0]]
            if isinstance(field, list):
                if parts[1] not in map(str, range(len(field))):
                    raise ValueError("unknown record")
            elif parts[1] not in field:
                raise ValueError("unknown field")
        for view, prior, posterior in row["updates"]:
            if view not in views or not all(isfinite(p) and 0 <= p <= 1 for p in (prior, posterior)):
                raise ValueError("invalid update")


def metrics(items):
    n = len(items)
    counts = Counter()
    by_score = defaultdict(Counter)
    calibration = defaultdict(list)
    features = defaultdict(Counter)
    gains = defaultdict(list)
    for row, gold, feature, pointers in items:
        label, p = row["label"], row["p"]
        failed = row.get("failed", False)
        correct = label == gold and not failed
        counts["correct"] += correct
        counts["answered"] += label != "abstain" and not failed
        counts["wrong_answer"] += label != "abstain" and label != gold and not failed
        counts["localized"] += correct and set(row["evidence"]) == set(pointers)
        counts["tokens"] += row["tokens"]
        counts["prompt"] += row["prompt_tokens"]
        counts["failed"] += failed
        if gold == "abstain":
            counts["ambiguous"] += 1
            counts["abstained_correctly"] += correct
            continue
        y = int(gold == "violation")
        by_score[p][y] += 1
        counts["positive" if y else "negative"] += 1
        counts["brier"] += (p - y) ** 2
        calibration[min(9, int(10*p))].append(p-y)
        if not y:
            features[feature]["negative"] += 1
            features[feature]["fp"] += label == "violation"
        for view, prior, posterior in row["updates"]:
            q0, q1 = (prior, posterior) if y else (1-prior, 1-posterior)
            gains[view].append(log2(max(1e-6,q1)/max(1e-6,q0)))
    pos, neg = counts["positive"], counts["negative"]
    tp = fp = auc = ap = r01 = r05 = 0
    for _, group in sorted(by_score.items(), reverse=True):
        dp, dn = group[1], group[0]
        auc += dn * (tp + dp/2)
        tp, fp = tp+dp, fp+dn
        ap += dp*tp/(tp+fp)
        if fp <= 0.01*neg:
            r01 = tp
        if fp <= 0.05*neg:
            r05 = tp
    tokens = counts["tokens"]
    return {"cases": n, "positive": pos, "negative": neg, "failed": counts["failed"],
            "accuracy": counts["correct"]/n, "auroc": auc/(pos*neg), "auprc_ap": ap/pos,
            "recall_at_1pct": r01/pos, "recall_at_5pct": r05/pos, "brier": counts["brier"]/(pos+neg),
            "ece10": fsum(abs(fsum(v)) for v in calibration.values())/(pos+neg),
            "coverage": counts["answered"]/n, "selective_risk": counts["wrong_answer"]/counts["answered"] if counts["answered"] else None,
            "ambiguous_abstention": counts["abstained_correctly"]/counts["ambiguous"],
            "localized_correct": counts["localized"]/n,
            "correct_per_1000_completion_tokens": 1000*counts["correct"]/tokens if tokens else None,
            "correct_per_1000_total_tokens": (1000*counts["correct"]/(tokens+counts["prompt"])
                                              if tokens+counts["prompt"] else None),
            "completion_tokens": tokens, "prompt_tokens": counts["prompt"],
            "ordinary_js_fpr": {k: v["fp"]/v["negative"] for k,v in features.items()},
            "mean_log_score_gain_bits": {k: fsum(v)/len(v) for k,v in gains.items()}}


def score(split, transcript, draws=None):
    public = manifest(split)
    validate(public, transcript)
    rows = {r["id"]: r for r in bank(split)}
    groups = defaultdict(list)
    for p in transcript["predictions"]:
        r = rows[p["id"]]
        groups[r["root"]].append((p, r["expected"], r["feature"], interpret(r["observation"])[1]))
    def flatten(batches):
        return [item for batch in batches for item in batch]
    result = metrics(flatten(groups.values()))
    result["families"] = {f: metrics(flatten(g for (family,_),g in groups.items() if family == f))
                          for f in CONFIG[split]}
    rng = Random(CONFIG["seed"])
    clusters = list(groups.values())
    samples = defaultdict(list)
    for _ in range(CONFIG["bootstrap"] if draws is None else draws):
        replica = metrics(flatten(rng.choices(clusters, k=len(clusters))))
        for k,v in replica.items():
            if isinstance(v, float):
                samples[k].append(v)
            elif isinstance(v, dict):
                for subkey, number in v.items():
                    samples[f"{k}/{subkey}"].append(number)
    result["root_bootstrap_95"] = {}
    for k,values in samples.items():
        values.sort()
        result["root_bootstrap_95"][k] = [values[int((len(values)-1)*q)] for q in (.025,.975)]
    return result
