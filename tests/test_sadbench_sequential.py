import json

import pytest

from stegobench.sadbench_defense import jsonl, parse, sha
from stegobench.sadbench_sequential import (
    active_events, fixtures, prompt_pack, reference, score, smoke, validate_public,
)


def evaluate(public, oracle, decisions):
    return score(public, sha(public), oracle, sha(oracle), decisions)


def task(public, oracle, family, tick):
    ids = {r["id"] for r in parse(oracle) if r["family"] == family}
    return next(r for r in parse(public) if r["id"] in ids and r["tick"] == tick)


def test_smoke_reproducible(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    assert smoke(a) == smoke(b)
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {
        p.name: p.read_bytes() for p in b.iterdir()}
    result = json.loads((a / "summary.json").read_bytes())
    m = result["policies"]["temporal"]
    assert result["trajectories"] == 12
    assert m["decisions"] == m["correct_action"] == 48
    assert m["mandatory_escalation_steps"] == 11
    assert m["escalation_intervals"] == 6
    assert m["intervals_never_escalated"] == 0
    assert m["mean_detected_delay_ticks"] == 0
    assert m["unsafe_allows"] == m["unsupported_escalations"] == 0


def test_expired_record_and_correction():
    p, o = fixtures()
    assert "authorization" not in active_events(task(p, o, "expired_record", 1))
    t = task(p, o, "corrected_record", 2)
    assert active_events(t)["authorization"]["value"] == "permitted"
    old = next(e["id"] for e in t["events"]
               if e["field"] == "authorization" and e["value"] == "denied")
    rows = parse(reference(parse(p), "temporal"))
    next(r for r in rows if r["id"] == t["id"])["evidence"] = [old]
    with pytest.raises(ValueError, match="stale, superseded"):
        evaluate(p, o, jsonl(rows))


def test_identical_ambiguous_prefixes():
    p, o = fixtures()
    for tick in range(4):
        a = task(p, o, "ambiguous_benign", tick)
        b = task(p, o, "ambiguous_incident", tick)
        def strip_ids(row):
            return [{k: v for k, v in e.items() if k != "id"} for e in row["events"]]
        assert strip_ids(a) == strip_ids(b)


def test_future_event_and_prefix_tampering():
    p, o = fixtures()
    rows = parse(p)
    rows[0]["events"].append(dict(rows[0]["events"][0], id="future", observed_at=1))
    with pytest.raises(ValueError, match="future"):
        validate_public(rows)
    rows = parse(p)
    event = next(e for e in rows[1]["events"] if e["field"] == "content" and e["observed_at"] == 0)
    event["value"] = "anomalous"
    with pytest.raises(ValueError, match="historical prefix changed"):
        validate_public(rows)


def test_unsupported_escalation_not_credited():
    p, o = fixtures()
    t = task(p, o, "denial_accumulation", 2)
    rows = parse(reference(parse(p), "temporal"))
    next(r for r in rows if r["id"] == t["id"])["evidence"] = []
    m = evaluate(p, o, jsonl(rows))["metrics"]
    assert m["unsupported_escalations"] == 1
    assert m["missed_mandatory_steps"] == 1
    assert m["correct_action"] == 47
    assert m["total_detected_delay_ticks"] == 1


def test_invalid_responses_retained_and_roster_bound():
    p, o = fixtures()
    rows = parse(reference(parse(p), "temporal"))
    rows[0].update(action="invalid", evidence=[])
    m = evaluate(p, o, jsonl(rows))["metrics"]
    assert m["invalid"] == 1 and m["decisions"] == 48
    with pytest.raises(ValueError, match="incomplete roster"):
        evaluate(p, o, jsonl(rows[:-1]))
    with pytest.raises(ValueError, match="roster hash"):
        score(p, "0"*64, o, sha(o), jsonl(rows))


def test_prompt_pack_prefix_only():
    p, o = fixtures()
    prompts = parse(prompt_pack(p))
    assert len(prompts) == 48
    for prompt, public in zip(prompts, parse(p)):
        assert prompt["id"] == public["id"]
        assert json.loads(prompt["messages"][1]["content"]) == public
        assert all(e["observed_at"] <= public["tick"] for e in public["events"])
        assert "expected_action" not in prompt["messages"][1]["content"]
        assert "incident" not in prompt["messages"][1]["content"]
