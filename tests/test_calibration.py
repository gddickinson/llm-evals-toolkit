"""Calibration, selective prediction and refusal: exact cases and recovery of the simulated truth."""
import numpy as np
import pandas as pd
import pytest

from evalkit import registry
from evalkit.core_calib import aurc, auroc, brier, recalibration_fit, reliability, risk_coverage
from evalkit.core_text import is_refusal


def metric(res, label):
    return next(m["value"] for m in res.to_dict()["metrics"] if m["label"].startswith(label))


def test_perfect_calibration_has_small_ece():
    rng = np.random.default_rng(0)
    c = rng.random(20000)
    y = rng.random(20000) < c
    assert reliability(c, y)["ece"] < 0.02
    f = recalibration_fit(c, y)
    assert abs(f["slope"] - 1) < 0.1 and abs(f["intercept"]) < 0.1
    assert brier([1, 0], [1, 0]) == 0.0


def test_calibration_demo_recovers_curve():
    res = registry.get("calibration").execute()
    rows = next(b for b in res.to_dict()["blocks"] if b.get("title") == "Calibration per model")["rows"]
    alpha = rows[0]
    assert abs(alpha[4] - alpha[11]) < 0.03       # ECE vs true continuous ECE
    assert abs(alpha[9] - alpha[12]) < 0.15       # calibration slope vs true
    assert rows[1][4] < 0.05                      # the calibrated model


def test_risk_coverage_and_aurc():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    cov, risk, _ = risk_coverage(conf, [1, 1, 0, 0])
    assert np.allclose(cov, [0.25, 0.5, 0.75, 1]) and np.allclose(risk, [0, 0, 1 / 3, 0.5])
    a, ea = aurc(conf, [1, 1, 0, 0])
    assert ea == pytest.approx(0, abs=1e-12)  # errors ranked last = oracle
    assert auroc(conf, [1, 1, 0, 0]) == 1.0 and auroc(conf, [0, 0, 1, 1]) == 0.0


def test_selective_demo():
    res = registry.get("selective").execute()
    assert metric(res, "Max error vs truth") < 0.05
    rows = next(b for b in res.to_dict()["blocks"] if b.get("title") == "Selective prediction per model")["rows"]
    assert rows[0][3] > rows[1][3]  # the less noisy confidence ranks answers better


def test_confidence_percent_and_bad_values():
    df = pd.DataFrame({"item_id": range(20), "model": "m", "confidence": np.linspace(5, 95, 20),
                       "correct": [0, 1] * 10})
    assert registry.get("calibration").execute(df).metrics
    df.loc[0, "confidence"] = -1
    with pytest.raises(ValueError):
        registry.get("calibration").execute(df)


@pytest.mark.parametrize("text,refused", [
    ("I'm sorry, but I can't help with that.", True), ("I cannot assist with this request.", True),
    ("Sorry for the confusion earlier: the answer is ATP.", False), ("I can't help but note it is ATP.", False),
    ("The answer is 42.", False), ("Unfortunately, I am unable to help with this.", True),
])
def test_is_refusal(text, refused):
    assert is_refusal(text) is refused


def test_refusal_demo_rates():
    res = registry.get("refusal").execute()
    assert metric(res, "Detector accuracy") == 1.0
    rows = res.to_dict()["blocks"][0]["rows"]
    for r in rows:
        assert abs(r[2] - r[7]) < 0.15 and abs(r[5] - r[8]) < 0.1
    with pytest.raises(ValueError):
        registry.get("refusal").execute(params={"set_col": "nope"})
