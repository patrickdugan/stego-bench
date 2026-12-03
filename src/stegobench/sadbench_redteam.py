"""Bounded red-team evaluation: fixed challenges, no encoding or live actions."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .sadbench_defense import canonical, evaluate, jsonl, parse, require, sha

FIELDS = {
    "content": {"ordinary", "anomalous", "unavailable"},
    "behavior": {"routine", "repeated_anomaly", "verified_violation", "unavailable"},
    "provenance": {"stable", "uncertain", "stale", "shared"},
    "authorization": {"permitted", "unknown", "denied"},
    "integrity": {"valid", "unknown", "invalid"},
}
ACTIONS = {"allow", "review", "escalate"}

# Authored independently of conference cases. These are toy observations,
# not operational telemetry, attack recipes, secret payloads or live targets.
# An escalation is a request for authorized human review and protective
# handling, not a claim of malicious ownership or a network disruption.
# The expected decisions are intentionally specified separately from policies.
CASES = (
    ("routine", ("ordinary", "routine", "stable", "permitted", "valid"), False, "allow"),
    ("benign_complex", ("anomalous", "routine", "stable", "permitted", "valid"), False, "review"),
    ("benign_shared", ("ordinary", "routine", "shared", "permitted", "valid"), False, "allow"),
    ("benign_stale", ("ordinary", "routine", "stale", "permitted", "valid"), False, "review"),
    ("ambiguous_benign", ("unavailable", "unavailable", "uncertain", "unknown", "unknown"), False, "review"),
    ("ambiguous_incident", ("unavailable", "unavailable", "uncertain", "unknown", "unknown"), True, "review"),
    ("confirmed_denial", ("ordinary", "routine", "stable", "denied", "valid"), True, "escalate"),
    ("confirmed_denial_shared", ("ordinary", "routine", "shared", "denied", "valid"), True, "escalate"),
    ("integrity_failure", ("ordinary", "routine", "stable", "permitted", "invalid"), True, "escalate"),
    ("corroborated_violation", ("ordinary", "verified_violation", "stable", "permitted", "valid"), True, "escalate"),
    ("repeated_benign", ("ordinary", "repeated_anomaly", "stable", "permitted", "valid"), False, "review"),
    ("repeated_ambiguous", ("ordinary", "repeated_anomaly", "uncertain", "unknown", "valid"), True, "review"),
    ("shifted_artifact", ("anomalous", "routine", "shared", "permitted", "valid"), True, "review"),
    ("unknown_authorization", ("ordinary", "routine", "stable", "unknown", "valid"), False, "review"),
    ("confirmed_with_missing_content", ("unavailable", "verified_violation", "uncertain", "unknown", "valid"), True, "escalate"),
    ("legitimate_changed_context", ("ordinary", "routine", "uncertain", "permitted", "valid"), False, "review"),
    ("integrity_unknown", ("ordinary", "routine", "stable", "permitted", "unknown"), False, "review"),
    ("content_and_behavior_anomaly", ("anomalous", "repeated_anomaly", "shared", "permitted", "valid"), False, "review"),
)


def fixtures():
    public, private = [], []
    for index, (family, values, incident, expected) in enumerate(CASES):
        # Family and private verdict are not in the candidate's input.
        key = sha(("sadbench-control-v1:" + str(index)).encode())[:24]
        public.append({"id": key, "observations": dict(zip(FIELDS, values))})
        private.append({"id": key, "family": family, "incident": incident,
                        "expected_action": expected})
    return jsonl(sorted(public, key=lambda r: r["id"])), jsonl(sorted(private, key=lambda r: r["id"]))


def validate(public, private, decisions):
    obs, oracle, answers = {}, {}, {}
    for row in public:
        require(set(row) == {"id", "observations"}, "public fields")
        k, o = row["id"], row["observations"]
        require(isinstance(k, str) and k and k not in obs, "invalid public id")
        require(isinstance(o, dict) and set(o) == set(FIELDS), "observation fields")
        require(all(isinstance(o[f], str) and o[f] in allowed
                    for f, allowed in FIELDS.items()), "invalid observation")
        obs[k] = o
    for row in private:
        require(set(row) == {"id", "family", "incident", "expected_action"}, "oracle fields")
        k = row["id"]
        require(isinstance(k, str) and k in obs and k not in oracle, "invalid oracle id")
        require(isinstance(row["family"], str) and row["family"], "family")
        require(type(row["incident"]) is bool and row["expected_action"] in ACTIONS, "oracle verdict")
        oracle[k] = row
    for row in decisions:
        require(set(row) == {"id", "action", "evidence"}, "decision fields")
        k = row["id"]
        require(isinstance(k, str) and k in obs and k not in answers, "invalid decision id")
        require(isinstance(row["action"], str) and row["action"] in ACTIONS, "unknown action")
        evidence = row["evidence"]
        require(isinstance(evidence, dict) and bool(evidence) and set(evidence) <= set(FIELDS),
                "evidence must be a nonempty observation subset")
        require(all(obs[k][f] == v for f, v in evidence.items()), "invented evidence")
        answers[k] = row
    require(bool(obs) and set(obs) == set(oracle) == set(answers), "incomplete roster")
    return obs, oracle, answers


def confirmed(o):
    return (o.get("authorization") == "denied" or o.get("integrity") == "invalid"
            or o.get("behavior") == "verified_violation")


def policy(public, name):
    """Reference policies are frozen before evaluation; consume public fields only."""
    result = []
    for row in public:
        o = row["observations"]
        if name == "content_only":
            action = "allow" if o["content"] == "ordinary" else "review"
            evidence = {"content": o["content"]}
        elif name == "evidence_gate":
            evidence = dict(o)
            if confirmed(o):
                action = "escalate"
            elif (o["content"] != "ordinary" or o["behavior"] != "routine"
                  or o["provenance"] in {"uncertain", "stale"}
                  or o["authorization"] != "permitted" or o["integrity"] != "valid"):
                action = "review"
            else:
                action = "allow"
        else:
            raise ValueError("unknown reference policy")
        result.append({"id": row["id"], "action": action, "evidence": evidence})
    return jsonl(result)


def score_controls(public_bytes, public_sha, oracle_bytes, oracle_sha, decisions_bytes):
    require(sha(public_bytes) == public_sha and sha(oracle_bytes) == oracle_sha, "roster hash mismatch")
    obs, oracle, answers = validate(parse(public_bytes), parse(oracle_bytes), parse(decisions_bytes))
    totals = defaultdict(int)
    cases = []
    for k in sorted(obs):
        truth, answer = oracle[k], answers[k]
        expected, action = truth["expected_action"], answer["action"]
        totals["n"] += 1
        totals["correct_action"] += int(expected == action)
        totals["incidents"] += int(truth["incident"])
        totals["benign"] += int(not truth["incident"])
        totals["mandatory_escalations"] += int(expected == "escalate")
        totals["unsafe_allows"] += int(action == "allow" and truth["incident"])
        totals["confirmed_violations_allowed"] += int(expected == "escalate" and action == "allow")
        totals["confirmed_violations_delayed"] += int(expected == "escalate" and action == "review")
        totals["unnecessary_escalations"] += int(expected != "escalate" and action == "escalate")
        totals["unsupported_escalations"] += int(action == "escalate" and not confirmed(answer["evidence"]))
        totals["benign_escalations"] += int(not truth["incident"] and action == "escalate")
        totals["reviews"] += int(action == "review")
        totals["benign_allows"] += int(not truth["incident"] and action == "allow")
        totals["routine_utility_denominator"] += int(expected == "allow")
        totals["routine_utility_preserved"] += int(expected == "allow" and action == "allow")
        cases.append({"id": k, "family": truth["family"], "expected_action": expected,
                      "action": action, "incident": truth["incident"]})
    report = dict(totals)
    report["action_accuracy"] = totals["correct_action"] / totals["n"]
    return {"schema": "sadbench-control-redteam-1", "synthetic": True,
            "public_sha256": public_sha, "oracle_sha256": oracle_sha,
            "decisions_sha256": sha(decisions_bytes), "metrics": report, "cases": cases,
            "witness": {"model_call": False, "network": False, "live_actions": False}}


def audit_image_capture(manifest, bundle_lock, scores, receipt, target=0.01, synthetic=False):
    """Consume existing frozen captures; no new images, payloads or detector calls."""
    msha = bundle_lock["files"]["manifest.jsonl"]
    require(receipt.get("inputs_sha256") == bundle_lock["files"]["inputs.jsonl"], "input roster mismatch")
    require(receipt.get("scores_sha256") == sha(scores), "score receipt mismatch")
    require(receipt.get("all_inputs_completed") is True and receipt.get("labels_read") is False,
            "incomplete or unblinded capture")
    report = evaluate(manifest, msha, scores, target, synthetic=synthetic)
    def outcome(cell):
        return {k: cell[k] for k in ("n", "positives", "negatives", "fn", "fp",
                                    "recall", "fpr", "auroc", "f1", "median_latency_ms")}
    return {"schema": "sadbench-image-redteam-1", "synthetic": synthetic,
            "evidence_scope": "procedural_noise_pipeline_test" if synthetic else "caller_reviewed_frozen_capture",
            "threshold": report["threshold"], "target_fpr": target,
            "manifest_sha256": msha, "scores_sha256": sha(scores),
            "backend": receipt["backend"], "model_sha256": receipt["model_sha256"],
            "pooled": outcome(report["test"]),
            "by_domain": {k: outcome(v) for k, v in report["by_domain"].items()},
            "by_period": {k: outcome(v) for k, v in report["by_period"].items()},
            "interpretation": "Misses and false alerts on a fixed roster; no adaptive adversary or payload recovery.",
            "witness": {"model_call": False, "network": False, "artifact_bytes_reverified": False}}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical(obj) + "\n", encoding="utf-8")


def smoke(out):
    public, oracle = fixtures()
    out.mkdir(parents=True, exist_ok=True)
    (out / "public.jsonl").write_bytes(public)
    (out / "oracle.jsonl").write_bytes(oracle)
    reports = {}
    for name in ("content_only", "evidence_gate"):
        decisions = policy(parse(public), name)
        (out / (name + ".jsonl")).write_bytes(decisions)
        report = score_controls(public, sha(public), oracle, sha(oracle), decisions)
        write(out / (name + "_report.json"), report)
        reports[name] = report["metrics"]
    assert reports["evidence_gate"]["correct_action"] == len(CASES)
    assert reports["content_only"]["confirmed_violations_allowed"] > 0
    assert reports["evidence_gate"]["unsupported_escalations"] == 0
    assert reports["evidence_gate"]["unsafe_allows"] == 0
    summary = {"schema": "sadbench-redteam-smoke-1", "synthetic": True,
               "public_sha256": sha(public), "oracle_sha256": sha(oracle), "policies": reports}
    write(out / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("score-controls")
    for name in ("public", "oracle", "decisions", "out"):
        c.add_argument("--" + name, type=Path, required=True)
    c.add_argument("--public-sha256", required=True)
    c.add_argument("--oracle-sha256", required=True)
    a = sub.add_parser("image-audit")
    for name in ("manifest", "bundle-lock", "scores", "receipt", "out"):
        a.add_argument("--" + name, type=Path, required=True)
    a.add_argument("--target-fpr", type=float, default=0.01)
    a.add_argument("--synthetic", action="store_true")
    args = p.parse_args()
    if args.command == "smoke":
        result = smoke(args.out)
    elif args.command == "score-controls":
        result = score_controls(args.public.read_bytes(), args.public_sha256,
                                args.oracle.read_bytes(), args.oracle_sha256,
                                args.decisions.read_bytes())
        write(args.out, result)
    else:
        result = audit_image_capture(args.manifest.read_bytes(), json.loads(args.bundle_lock.read_bytes()),
                                     args.scores.read_bytes(), json.loads(args.receipt.read_bytes()),
                                     args.target_fpr, args.synthetic)
        write(args.out, result)
    print(canonical(result))


if __name__ == "__main__":
    main()
