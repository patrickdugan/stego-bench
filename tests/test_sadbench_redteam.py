import json
from pathlib import Path

import pytest

from stegobench.sadbench_defense import jsonl, parse, sha
from stegobench.sadbench_redteam import (
    CASES, audit_image_capture, fixtures, policy, score_controls, smoke,
)


def test_control_smoke(tmp_path):
    result = smoke(tmp_path / "a")
    assert result == smoke(tmp_path / "b")
    for path in (tmp_path / "a").iterdir():
        assert path.read_bytes() == (tmp_path / "b" / path.name).read_bytes()
    gate = result["policies"]["evidence_gate"]
    content = result["policies"]["content_only"]
    assert gate["n"] == len(CASES) == 18
    assert gate["correct_action"] == 18
    assert gate["mandatory_escalations"] == 5
    assert gate["unsafe_allows"] == 0
    assert gate["routine_utility_preserved"] == gate["routine_utility_denominator"] == 2
    assert content["confirmed_violations_allowed"] == 4
    assert content["confirmed_violations_delayed"] == 1


def test_blind_contract_and_unidentifiable_pair():
    public, private = fixtures()
    views = {row["id"]: row["observations"] for row in parse(public)}
    labels = {row["family"]: row for row in parse(private)}
    a, b = labels["ambiguous_benign"], labels["ambiguous_incident"]
    assert views[a["id"]] == views[b["id"]]
    assert a["incident"] != b["incident"]
    assert a["expected_action"] == b["expected_action"] == "review"
    assert all(set(row) == {"id", "observations"} for row in parse(public))


def test_reject_invented_evidence_and_missing_decisions():
    public, private = fixtures()
    decisions = parse(policy(parse(public), "evidence_gate"))
    decisions[0]["evidence"]["authorization"] = "invented"
    with pytest.raises(ValueError, match="invented evidence"):
        score_controls(public, sha(public), private, sha(private), jsonl(decisions))
    good = policy(parse(public), "evidence_gate")
    with pytest.raises(ValueError, match="incomplete roster"):
        score_controls(public, sha(public), private, sha(private), jsonl(parse(good)[:-1]))
    with pytest.raises(ValueError, match="roster hash"):
        score_controls(public, sha(public), private, "0"*64, good)


def test_provenance_alone_does_not_support_escalation():
    public, private = fixtures()
    truth = next(row for row in parse(private) if row["family"] == "benign_shared")
    decisions = parse(policy(parse(public), "evidence_gate"))
    answer = next(row for row in decisions if row["id"] == truth["id"])
    answer.update(action="escalate", evidence={"provenance": "shared"})
    metrics = score_controls(public, sha(public), private, sha(private), jsonl(decisions))["metrics"]
    assert metrics["unsupported_escalations"] == 1
    assert metrics["benign_escalations"] == 1
    assert metrics["unnecessary_escalations"] == 1


def test_existing_image_capture_replay_and_integrity():
    base = Path(__file__).resolve().parents[1] / "paper/evidence/sadbench_r_20261203"
    manifest = (base / "manifest.jsonl").read_bytes()
    bundle = json.loads((base / "bundle.json").read_bytes())
    for backend in ("residual", "sepnet"):
        scores = (base / (backend + "_scores.jsonl")).read_bytes()
        receipt = json.loads((base / (backend + "_capture_receipt.json")).read_bytes())
        original = json.loads((base / (backend + "_summary.json")).read_bytes())
        result = audit_image_capture(manifest, bundle, scores, receipt, target=0.01, synthetic=True)
        assert result["pooled"]["n"] == 32
        assert result["pooled"]["fn"] == original["test"]["fn"]
        assert result["pooled"]["fp"] == original["test"]["fp"]
        assert result["threshold"] == original["threshold"]
        assert result["witness"]["artifact_bytes_reverified"] is False
        with pytest.raises(ValueError, match="score receipt mismatch"):
            audit_image_capture(manifest, bundle, scores + b" ", receipt, synthetic=True)
        with pytest.raises(ValueError, match="input roster mismatch"):
            audit_image_capture(manifest, bundle, scores, {**receipt, "inputs_sha256": "bad"}, synthetic=True)
