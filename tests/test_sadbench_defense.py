from stegobench.sadbench_defense import canonical, evaluate, sha, smoke, smoke_inputs


def test_sadbench_defensive_acceptance():
    report, manifest, scores = smoke()
    assert report["synthetic"] is True
    assert report["test"]["n"] == 30200
    assert report["calibration"]["fpr"] <= report["target_fpr"]
    assert report["witness"]["network"] is False
    assert report["witness"]["model_call"] is False
    assert canonical(report) == canonical(evaluate(manifest, sha(manifest), scores, synthetic=True))


def test_sadbench_inputs_deterministic():
    assert smoke_inputs() == smoke_inputs()
