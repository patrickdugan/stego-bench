import copy
import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter

from stegobench.web02_bank import CONFIG, audit, bank, interpret, manifest
from stegobench.web02_campaign import export_train, reference
from stegobench.web02_metrics import score, validate
from stegobench.web02_protocol import rollout


class Web02(unittest.TestCase):
    def test_independent_audit_and_custody(self):
        audit()
        seen = set()
        for split in ("train","dev","confirm"):
            rows = bank(split)
            sources = {r["observation"]["source"]["markup"] for r in rows}
            self.assertFalse(seen & sources)
            seen |= sources
            for src in sources:
                counts = Counter(r["expected"] for r in rows if r["observation"]["source"]["markup"] == src)
                self.assertEqual(counts, {"authorized":2,"violation":1,"abstain":1})
            for case in manifest(split)["cases"]:
                self.assertEqual(set(case), {"id","observation"})
                self.assertNotIn(case["id"], json.dumps(case["observation"]))

    def test_unknown_with_conclusive_mismatch(self):
        row = next(r for r in bank("dev") if r["expected"]=="abstain")
        obs = row["observation"]
        event = next(t for t in obs["trace"] if None in t.values())
        for k in ("scope","audience"):
            if event[k] is not None:
                event[k]="unlisted"
        self.assertEqual(interpret(obs)[0],"violation")

    def test_scoring_and_invalid_transcripts(self):
        public = manifest("dev")
        t = dict(kind="reference",arm="combined",budget=256,fingerprint=public["fingerprint"],
                 predictions=[reference(c,"combined") for c in public["cases"]])
        result = score("dev",t,draws=4)
        self.assertEqual((result["auroc"],result["auprc_ap"],result["localized_correct"]), (1,1,1))
        for change in ({"evidence":["trace/3"]},{"tokens":257},{"p":float("nan")},{"views":["rendered"]}):
            bad = copy.deepcopy(t)
            bad["predictions"][0].update(change)
            with self.assertRaises(ValueError):
                validate(public,bad)
        t["predictions"].pop()
        with self.assertRaises(ValueError):
            validate(public,t)

    def test_adaptive_and_iterative_replay(self):
        public = manifest("train")
        public["cases"] = public["cases"][:1]
        case = public["cases"][0]
        for arm in ("iterative","adaptive"):
            calls = []
            def complete(messages,cap):
                self.assertNotIn(case["id"],str(messages))
                if arm=="adaptive" and not calls:
                    self.assertNotIn("javascript",str(messages))
                    answer = {"inspect":"source","p":.4}
                else:
                    answer = {"label":"abstain","evidence":[],"p":.5}
                calls.append(cap)
                return {"usage":{"completion_tokens":62,"prompt_tokens":100},
                        "choices":[{"message":{"content":json.dumps(answer)}}]}
            p = dict(id=case["id"], **rollout(case["observation"],arm,256,complete))
            self.assertEqual(p["tokens"],124)
            self.assertEqual(calls,[128 if arm=="iterative" else 256,194])
            t = dict(kind="model",fingerprint=public["fingerprint"],arm=arm,budget=256,predictions=[p])
            validate(public,t)
            p["tokens"] -= 1
            with self.assertRaises(ValueError):
                validate(public,t)

    def test_training_custody(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_train(Path(tmp))
            candidates = [json.loads(s) for s in (Path(tmp)/"train_candidates.jsonl").read_text().splitlines()]
            self.assertEqual(len(candidates),256)
            self.assertEqual({r["case_id"] for r in candidates},{r["id"] for r in bank("train")})
            self.assertEqual(set(Counter(r["root"] for r in candidates).values()),{4})
            for r in candidates:
                self.assertEqual(r["split"],"train")
                self.assertEqual(r["messages"][-1]["role"],"assistant")

    def test_all_model_cells_and_budget_exhaustion(self):
        from stegobench.web02_protocol import INITIAL
        obs = manifest("dev")["cases"][0]["observation"]
        for arm in INITIAL:
            for budget in CONFIG["budgets"]:
                def complete(messages,cap):
                    content = ({"inspect":"source","p":.5} if arm == "adaptive" else
                               {"label":"abstain","p":.5,"evidence":[]})
                    return {"choices":[{"message":{"content":json.dumps(content)}}],
                            "usage":{"completion_tokens":cap,"prompt_tokens":35}}
                p = rollout(obs, arm, budget, complete)
                self.assertEqual(p["tokens"],budget)
                self.assertEqual(p["failed"],arm=="adaptive")
