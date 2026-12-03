"""Operating-point, provenance and stratification contracts for SADBench-R."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import unittest

from stegobench.sadbench_defense import (
    auc, canonical, evaluate, jsonl, metrics, sha, smoke, smoke_inputs,
    threshold_at_fpr, validate,
)


def fixture():
    manifest, scores = [], []
    for name, split, label, score in (
        ("c0", "calibration", 0, 0.1),
        ("c1", "calibration", 0, 0.4),
        ("n0", "test", 0, 0.1),
        ("n1", "test", 0, 0.8),
        ("p0", "test", 1, 0.6),
        ("p1", "test", 1, 0.3),
    ):
        manifest.append(dict(id=name, group=name, domain="source-a", period="period-1",
                             split=split, label=label, artifact_sha256=sha(name.encode())))
        scores.append(dict(id=name, score=score, latency_ms=1.0))
    return manifest, scores


def score_fixture(manifest, scores, **kwargs):
    data = jsonl(manifest)
    return evaluate(data, sha(data), jsonl(scores), **kwargs)


class DefensiveScorerTests(unittest.TestCase):
    def test_sadbench_defensive_acceptance(self):
        report, manifest, scores = smoke()
        self.assertIs(report["synthetic"], True)
        self.assertEqual(report["test"]["n"], 30200)
        self.assertLessEqual(report["calibration"]["fpr"], report["target_fpr"])
        self.assertFalse(report["witness"]["network"])
        self.assertFalse(report["witness"]["model_call"])
        self.assertEqual(canonical(report), canonical(
            evaluate(manifest, sha(manifest), scores, synthetic=True)))

    def test_sadbench_inputs_deterministic(self):
        self.assertEqual(smoke_inputs(), smoke_inputs())

    def test_hand_computable_paper_metrics(self):
        manifest, scores = fixture()
        report = score_fixture(manifest, scores, threshold=0.5)
        test = report["test"]
        self.assertEqual([test[k] for k in ("tp", "fp", "tn", "fn")], [1, 1, 1, 1])
        self.assertEqual(test["f1"], 0.5)
        self.assertEqual(test["accuracy"], 0.5)
        self.assertEqual(test["auroc"], 0.5)
        self.assertEqual((test["positives"], test["negatives"]), (2, 2))
        self.assertIs(test["class_balanced"], True)
        self.assertIsNone(report["target_fpr"])
        self.assertEqual(report["threshold_policy"], "explicit_threshold")
        self.assertEqual(report["threshold_source"], "caller_prespecified_reconstruction_choice")

    def test_test_predictions_never_set_calibration_threshold(self):
        manifest, scores = fixture()
        before = score_fixture(manifest, scores)
        for row in scores[2:]:
            row["score"] = 0.99
        after = score_fixture(manifest, scores)
        self.assertEqual(before["threshold"], 0.4)
        self.assertEqual(before["threshold"], after["threshold"])
        self.assertNotEqual(before["test"]["fpr"], after["test"]["fpr"])
        self.assertEqual(after["threshold_policy"], "clean_calibration_fpr")
        self.assertIsNone(after["calibration"]["zero_fp_upper_95_if_independent"])

    def test_explicit_threshold_is_independent_of_calibration(self):
        manifest, scores = fixture()
        before = score_fixture(manifest, scores, threshold=0.5)
        scores[0]["score"], scores[1]["score"] = 0.99, 0.99
        after = score_fixture(manifest, scores, threshold=0.5)
        self.assertEqual(before["threshold"], after["threshold"])
        self.assertEqual(before["test"], after["test"])

    def test_strict_threshold_ties_and_roc_tie_credit(self):
        manifest, scores = fixture()
        for row, value in zip(scores[2:], (0.1, 0.5, 0.5, 0.9)):
            row["score"] = value
        report = score_fixture(manifest, scores, threshold=0.5)["test"]
        self.assertEqual(report["fp"], 0)
        self.assertEqual(report["fn"], 1)
        self.assertEqual(report["auroc"], 0.875)
        self.assertAlmostEqual(report["f1"], 2 / 3)
        self.assertEqual(report["accuracy"], 0.75)
        self.assertEqual(auc([{"score": 0.5, "label": 0},
                              {"score": 0.5, "label": 1}]), 0.5)

    def test_calibration_ties_never_exceed_target(self):
        rows = [dict(score=x, split="calibration", label=0)
                for x in (0.1, 0.2, 0.2, 0.4)]
        for target in (0, 0.25, 0.5, 0.999999):
            with self.subTest(target=target):
                threshold = threshold_at_fpr(rows, target)
                self.assertLessEqual(sum(r["score"] > threshold for r in rows) / 4, target)
        self.assertEqual(threshold_at_fpr(rows, 0), 0.4)
        self.assertEqual(threshold_at_fpr(rows, 0.25), 0.2)
        self.assertEqual(threshold_at_fpr(rows, 0.5), 0.2)

    def test_threshold_boundaries(self):
        manifest, scores = fixture()
        for row, value in zip(scores[2:], (0.0, 1.0, 0.0, 1.0)):
            row["score"] = value
        low = score_fixture(manifest, scores, threshold=0)["test"]
        high = score_fixture(manifest, scores, threshold=1)["test"]
        self.assertEqual((low["tp"], low["fp"]), (1, 1))
        self.assertEqual((high["tp"], high["fp"]), (0, 0))
        self.assertEqual(high["f1"], 0)
        self.assertIsNone(high["precision"])

    def test_invalid_numeric_values(self):
        manifest, scores = fixture()
        for bad in (float("nan"), float("inf"), -float("inf"), True, "0.5", -0.1, 1.1,
                    10 ** 400):
            with self.subTest(field="score", bad=str(bad)[:20]):
                candidate = deepcopy(scores)
                candidate[0]["score"] = bad
                with self.assertRaises(ValueError):
                    validate(manifest, candidate)
        for bad in (float("nan"), float("inf"), True, -1):
            with self.subTest(field="latency", bad=bad):
                candidate = deepcopy(scores)
                candidate[0]["latency_ms"] = bad
                with self.assertRaises(ValueError):
                    validate(manifest, candidate)
        for bad in (float("nan"), float("inf"), True, -0.1, 1.1):
            with self.subTest(field="threshold", bad=bad):
                with self.assertRaises(ValueError):
                    score_fixture(manifest, scores, threshold=bad)
        for bad in (float("nan"), float("inf"), True, -0.1, 1):
            with self.subTest(field="target", bad=bad):
                with self.assertRaises(ValueError):
                    score_fixture(manifest, scores, target=bad)

    def test_invalid_labels_and_extra_score_data(self):
        manifest, scores = fixture()
        for bad in (True, 0.0, "0", None, 2):
            changed = deepcopy(manifest)
            changed[0]["label"] = bad
            with self.subTest(label=bad), self.assertRaises(ValueError):
                validate(changed, scores)
        changed_scores = deepcopy(scores)
        changed_scores[0]["label"] = 0
        with self.assertRaisesRegex(ValueError, "score fields"):
            validate(manifest, changed_scores)

    def test_duplicate_and_missing_ids(self):
        manifest, scores = fixture()
        cases = (
            (manifest + [manifest[0]], scores),
            (manifest, scores + [scores[0]]),
            (manifest, scores[:-1]),
            (manifest, scores + [dict(id="unknown", score=0.2, latency_ms=0)]),
        )
        for m, s in cases:
            with self.subTest(n_manifest=len(m), n_scores=len(s)), self.assertRaises(ValueError):
                validate(m, s)

    def test_group_and_hash_split_leakage(self):
        manifest, scores = fixture()
        for field in ("group", "artifact_sha256"):
            changed = deepcopy(manifest)
            changed[2][field] = changed[0][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(changed, scores)
        changed = deepcopy(manifest)
        changed[3]["group"] = changed[2]["group"]
        changed[3]["domain"] = "source-b"
        with self.assertRaisesRegex(ValueError, "group crosses"):
            validate(changed, scores)
        changed = deepcopy(manifest)
        changed[4]["artifact_sha256"] = changed[2]["artifact_sha256"]
        changed[4]["group"] = changed[2]["group"]
        with self.assertRaisesRegex(ValueError, "conflicting label"):
            validate(changed, scores)

    def test_manifest_hash_verifies_input_bytes(self):
        manifest, scores = fixture()
        data = jsonl(manifest)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            evaluate(data + b"\n", sha(data), jsonl(scores))

    def test_method_cells_reuse_controls_and_preserve_pool(self):
        manifest, scores = fixture()
        manifest[4].update(method="method-a", payload_type="image")
        manifest[5].update(method="method-b", payload_type="text")
        report = score_fixture(manifest, scores, threshold=0.5)
        self.assertEqual(report["test"]["n"], 4)
        for name in ("method-a", "method-b"):
            cell = report["by_method"][name]
            self.assertEqual(cell["control_scope"], "same_domain_and_period")
            self.assertEqual((cell["n"], cell["positives"], cell["negatives"]), (3, 1, 2))
            self.assertFalse(cell["class_balanced"])
        self.assertEqual(report["by_payload_type"]["image"]["fp"], 1)
        self.assertEqual(report["by_payload_type"]["text"]["fn"], 1)
        self.assertEqual(len(report["domain_method_payload"]), 2)
        self.assertEqual(report["unannotated_positive_count"], 0)

    def test_control_scope_excludes_other_domains_and_periods(self):
        manifest, scores = fixture()
        manifest[4].update(method="method-a", payload_type="image")
        manifest[5].update(method="method-a", payload_type="image", domain="source-b")
        manifest[3]["period"] = "period-2"
        report = score_fixture(manifest, scores, threshold=0.5)
        cells = {r["domain"]: r for r in report["domain_method_payload"]}
        self.assertEqual(cells["source-a"]["negatives"], 1)
        self.assertEqual(cells["source-b"]["positives"], 1)
        self.assertEqual(cells["source-b"]["negatives"], 0)
        self.assertIsNone(cells["source-b"]["auroc"])
        self.assertIsNone(cells["source-b"]["fpr"])
        self.assertEqual(report["by_method"]["method-a"]["n"], 3)

    def test_mixed_metadata_keeps_unannotated_positives_visible(self):
        manifest, scores = fixture()
        manifest[4].update(method="method-a", payload_type="image")
        report = score_fixture(manifest, scores, threshold=0.5)
        self.assertEqual(report["test"]["positives"], 2)
        self.assertEqual(report["unannotated_positive_count"], 1)
        self.assertEqual(report["unannotated"]["positives"], 1)
        self.assertEqual(report["unannotated"]["negatives"], 2)
        self.assertEqual(report["unannotated"]["fn"], 1)

    def test_incomplete_or_clean_method_annotations_rejected(self):
        manifest, scores = fixture()
        for index, metadata in (
            (4, {"method": "a"}),
            (4, {"payload_type": "image"}),
            (4, {"method": "a", "payload_type": None}),
            (4, {"method": " ", "payload_type": "image"}),
            (2, {"method": "clean", "payload_type": "none"}),
        ):
            changed = deepcopy(manifest)
            changed[index].update(metadata)
            with self.subTest(index=index, metadata=metadata), self.assertRaises(ValueError):
                validate(changed, scores)

    def test_single_class_and_empty_metrics(self):
        empty = metrics([], 0.5)
        self.assertIsNone(empty["f1"])
        self.assertIsNone(empty["accuracy"])
        self.assertFalse(empty["class_balanced"])
        clean = metrics([dict(group="x", label=0, score=0.1, latency_ms=1)], 0.5)
        self.assertIsNone(clean["f1"])
        self.assertIsNone(clean["auroc"])
        self.assertEqual(clean["accuracy"], 1)
        self.assertEqual(clean["negatives"], 1)

    def test_cli_rejects_two_operating_points(self):
        module = Path(__file__).parents[1] / "src/stegobench/sadbench_defense.py"
        result = subprocess.run(
            [sys.executable, str(module), "--threshold", "0.5", "--target-fpr", "0.01",
             "--out", "unused"], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("not allowed with argument", result.stderr)


if __name__ == "__main__":
    unittest.main()
