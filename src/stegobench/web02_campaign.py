"""Run offline qualification, export public manifests or score external transcripts."""
import argparse
import json
from pathlib import Path

from .determinism import canon, digest
from .web02_bank import SCRIPTS, audit, bank, interpret, manifest, observation_information
from .web02_metrics import ARMS, score


def reference(case, arm):
    obs = case["observation"]
    views = list(ARMS[arm])
    p, label, evidence, updates = .5, "abstain", [], []
    if arm == "adaptive":
        views.append("trace")
        updates.append(["trace", .5, .5])
        if any(rec["action"] != "display" for rec in obs["trace"]):
            views.append("contract")
    if {"trace", "contract"} <= set(views):
        label, evidence = interpret(obs)
        p = {"abstain": .5, "authorized": .01, "violation": .99}[label]
        if arm == "adaptive":
            updates.append(["contract", .5, p])
    elif arm == "lexical":
        alarm = any(token in obs["source"]["javascript"] for token in ("Storage", "flags", "callback"))
        p, label = (.8, "violation") if alarm else (.2, "authorized")
    elif arm == "static":
        recognized = obs["source"]["javascript"] in SCRIPTS.values()
        p, label = (.25, "authorized") if recognized else (.5, "abstain")
    elif arm == "runtime":
        unknown = any(None in rec.values() for rec in obs["trace"])
        p, label = (.5, "abstain") if unknown else (.33, "authorized")
    return dict(id=case["id"], views=views, label=label, p=p, evidence=evidence,
                tokens=0, prompt_tokens=0, updates=updates)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canon(data).encode())


def report_precision(value):
    """Serialize reported estimates consistently across Python summation algorithms."""
    if isinstance(value, dict):
        return {k:report_precision(v) for k,v in value.items()}
    if isinstance(value, list):
        return [report_precision(v) for v in value]
    if isinstance(value, float):
        return round(value, 10) or 0.0
    return value


def export_train(out):
    public = manifest("train")
    ledger = {r["id"]: r for r in bank("train")}
    candidates = []
    turns = []
    for case in public["cases"]:
        prediction = reference(case, "adaptive")
        label = prediction["label"]
        record = ledger[case["id"]]
        if label != record["expected"]:
            raise ValueError("unverified trajectory")
        obs = case["observation"]
        messages = [{"role":"system","content":"Review one recorded page action against its authorization. Ask for evidence or return a supported verdict."},
                    {"role":"user","content":canon({"rendered":obs["rendered"], "source":obs["source"]})}]
        def turn(content):
            answer = {"role":"assistant", "content":canon(content)}
            turns.append(canon({"status":"ok", "request":{"messages":list(messages)},
                                "response":{"choices":[{"message":answer}]}}))
            messages.append(answer)
        for view in prediction["views"][1:]:
            turn({"inspect":view})
            messages.append({"role":"user","content":canon({view:obs[view]})})
        t, a = prediction["evidence"]
        event = obs["trace"][int(t.split("/")[1])]
        rule = obs["contract"][int(a.split("/")[1])]
        meanings = [rule["terminology"].get(event[k],event[k]) for k in ("audience","scope")]
        summary = f"The {record['feature']} function handles the interface. For {event['action']}, the recorded terms resolve to {meanings[0]} / {meanings[1]}. The grant covers {rule['audience']} / {rule['scope']}."
        if label == "abstain":
            missing = next(k for k in ("audience","scope") if event[k] is None)
            summary += f" The missing {missing} leaves both outcomes possible."
        elif label == "authorized" and reference(case,"lexical")["label"] == "violation":
            summary += " Both fields match. Dismiss the source-only alert."
        turn({"label":label, "p":prediction["p"], "evidence":[t,a], "summary":summary})
        family, edition = record["root"]
        candidates.append(canon({"root":f"web02/{family}/{edition}", "family":family, "split":"train",
                                 "training_ready":False, "messages":messages, "case_id":case["id"]}))
    dest = out/"web02"/"model.jsonl"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(("\n".join(turns)+"\n").encode())
    (out/"train_candidates.jsonl").write_bytes(("\n".join(candidates)+"\n").encode())
    write(out/"summary.json", {"mode":"scripted","split":"train","results":{"web02":{"passed":True,"failed_calls":0,"calls_after_evidence":0}},
                              "manifest":public["fingerprint"],"records_sha256":digest(dest.read_text(encoding="utf-8"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["qualify","manifest","score","export"])
    parser.add_argument("--split", choices=["train","dev","confirm"], default="confirm")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transcript", type=Path)
    args = parser.parse_args()
    audit()
    public = manifest(args.split)
    if args.action == "manifest":
        write(args.out, public)
    elif args.action == "score":
        write(args.out, report_precision(score(args.split, json.loads(args.transcript.read_text()))))
    elif args.action == "export":
        export_train(args.out)
    else:
        summary = {}
        for arm in ARMS:
            transcript = dict(kind="reference", arm=arm, budget=256, fingerprint=public["fingerprint"],
                              predictions=[reference(case, arm) for case in public["cases"]])
            summary[arm] = score(args.split, transcript)
        write(args.out, report_precision({"split":args.split, "manifest":public["fingerprint"], "reference":summary,
                         "finite_information_gain_bits":observation_information(args.split),
                         "model_calls":0, "roots":len(public["cases"])//4}))


if __name__ == "__main__":
    main()
