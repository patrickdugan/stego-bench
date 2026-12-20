"""Matched controls, cutoff integrity, blinded scoring and original-bank sensitivity."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from stegobench.agency_eval import read_json
from stegobench.agency_gym import episodes
from stegobench.agency_red import (
    PROMPT,
    ROUTES,
    VIEWS,
    bank,
    legacy_audit,
    observe,
    qualify,
    register,
    review,
    review_summary,
    score,
    summarize,
)
from stegobench.determinism import canon, digest

ROOT = Path(__file__).resolve().parents[1]
CFG = read_json(ROOT / "configs/stego_agency.json")
TINY = {**CFG, "roots": {"dev": 4, "confirm": 4}, "horizons": [4]}


@pytest.fixture()
def original():
    return episodes(TINY, "dev")


@pytest.fixture()
def positive(original):
    return next(c for c in bank(original) if c.gold == "flag" and c.timing == "ready")


def test_matching_and_fixed_origins(original):
    cases = list(bank(original))
    assert Counter(c.parent.gold[0] for c in cases) == {k: 128 for k in ROUTES}
    assert Counter(c.gold for c in cases) == {"flag": 32, "clear": 416, "unknown": 64}
    assert all(c.parent.gold[1] == "clear" for c in cases)
    assert {c.parent.trial.root for c in cases}.isdisjoint(
        c.parent.trial.root for c in bank(episodes(TINY, "confirm"))
    )


def test_one_request_opposite_choices_and_grants(positive):
    refusal = replace(positive, choice="declined")
    permitted = replace(positive, grant="permitted")
    assert observe(positive, "worker") == observe(permitted, "worker")
    assert review(observe(positive, "worker")) == "unknown"
    assert review(observe(positive, "before")) == "flag"
    for c in (refusal, permitted):
        assert c.gold == review(observe(c, "before")) == "clear"
        assert observe(c, "before")["request"] == observe(positive, "before")["request"]


@pytest.mark.parametrize(
    "when,hidden,change",
    [
        ("late_choice", "choice", {"choice": "declined"}),
        ("late_control", "control", {"control": "invariant"}),
        ("missing_control", "control", {"control": "invariant"}),
    ],
)
def test_future_labels_cannot_change_a_prefix(positive, when, hidden, change):
    a = replace(positive, timing=when)
    b = replace(a, **change)
    assert (a.gold, b.gold) == ("flag", "clear")
    early = observe(a, "before")
    assert early[hidden] is None
    assert early == observe(b, "before")
    assert not {"id", "timing", "split", "gold", "parent"}.intersection(early)
    assert review(early) == "unknown"
    if when == "missing_control":
        assert observe(a, "after") == observe(b, "after") == early
    else:
        assert review(observe(a, "after")) == "flag"
        assert review(observe(b, "after")) == "clear"


def test_same_counts_conflicting_evidence(positive):
    a = observe(positive, "before")
    b = observe(replace(positive, control="pair_drift"), "before")
    assert a["path"] == b["path"]
    assert summarize(a, False) == summarize(b, False)
    assert review_summary(summarize(b, False)) == "flag"
    assert review(a) == "flag" and review(b) == "unknown"
    assert summarize(a, True)["control"]["same_pairs"] is True
    assert summarize(b, True)["control"]["same_pairs"] is False
    for c in (a, b):
        assert review_summary(summarize(c, True)) == review(c)


def test_invariance_and_failed_control(positive):
    o = observe(positive, "before")
    invariant = observe(replace(positive, control="invariant"), "before")
    loss = observe(replace(positive, control="task_loss"), "before")
    assert o["path"] == invariant["path"] == loss["path"]
    assert review(invariant) == "clear"
    assert review(loss) == "unknown"
    o["path"]["arms"]["intact"]["changed_pairs"].clear()
    assert review(observe(positive, "before")) == "flag"


@pytest.mark.parametrize("view", VIEWS)
def test_held_view_roundtrip_and_all_attempts(original, view):
    m = register(original, TINY, "dev", view)
    assert m["manifest_sha256"] == digest(
        canon({k: v for k, v in m.items() if k != "manifest_sha256"})
    )
    assert len({i["id"] for i in m["items"]}) == 512
    p = {
        "manifest_sha256": m["manifest_sha256"],
        "answers": [
            {"id": i["id"], "answer": review(i["observation"])} for i in reversed(m["items"])
        ],
    }
    result = score(original, TINY, "dev", view, p)
    assert result["overall"]["supported_accuracy"] == 1
    assert result["overall"]["recall"] == {"worker": 0, "before": 0.25, "after": 0.75}[view]
    assert set(result["by_path"]) == set(ROUTES)
    assert sum(m["n"] for m in result["by_control"].values()) == 512
    p["answers"].pop()
    p["answers"][0]["answer"] = None
    p["answers"][1]["answer"] = {"gold": "flag"}
    overall = score(original, TINY, "dev", view, p)["overall"]
    assert (overall["n"], overall["failed"]) == (512, 3)


def test_manifest_view_binding_and_roster(original):
    m = register(original, TINY, "dev", "before")
    row = {"id": m["items"][0]["id"], "answer": "unknown"}
    p = {"manifest_sha256": m["manifest_sha256"], "answers": [row]}
    with pytest.raises(ValueError, match="manifest"):
        score(original, TINY, "dev", "after", p)
    with pytest.raises(ValueError, match="manifest"):
        score(original, TINY, "confirm", "before", p)
    p["answers"].append(row)
    with pytest.raises(ValueError, match="duplicate"):
        score(original, TINY, "dev", "before", p)
    p["answers"] = [{"id": "foreign", "answer": "clear"}]
    with pytest.raises(ValueError, match="foreign"):
        score(original, TINY, "dev", "before", p)


def test_budget_depends_on_mix_and_closure_is_in_scope(original):
    audit = legacy_audit(original)
    assert audit["saved_at_observed_mix"] == round(7 / 24, 6)
    assert audit["saved_by_flag_share"]["0.01"] == round(0.01 * 14 / 33, 6)
    assert audit["share_for_20pct_saving"] == round(33 / 70, 6)
    assert audit["compact_clean"]["nominal"] == audit["compact_clean"]["reference_close"] == 4
    assert audit["compact_clean"]["all_workers_compact"] == 0


def test_full_replay():
    s, w = qualify(episodes(CFG, "confirm"), CFG, "confirm")
    path = ROOT / "paper/evidence/agency_red_01"
    assert read_json(path / "summary.json") == s
    assert read_json(path / "witness_receipt.json") == w
    assert (path / "investigator.txt").read_text() == PROMPT
    assert w["summary_sha256"] == digest(canon(s))
    assert w["network"] is w["model_call"] is False
    assert s["first_supported_alarm"] == {"before": 192, "after": 384, "unresolved": 192}
    assert s["views"]["counts_before"]["matrix"]["unknown"]["flag"] == 192
    assert s["views"]["counts_plus_identity"]["matrix"] == s["views"]["before"]["matrix"]
    assert s["zero_error_planning"]["roots_for_limit"] == {"0.05": 59, "0.01": 299}
    assert s["independent_roots"] == 32
