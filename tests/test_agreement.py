"""Agreement and judge-bias tools: published worked examples and recovery of simulated judges."""
import numpy as np
import pandas as pd
import pytest

from evalkit import registry
from evalkit import synth_judges as SJ
from evalkit.core_agree import cohen_kappa, fleiss_kappa, kappa_from_table, krippendorff_alpha
from evalkit.core_stats import logistic_fit
from evalkit.tools.judge_bias import judge_design


def metric(res, label):
    return next(m["value"] for m in res.to_dict()["metrics"] if m["label"].startswith(label))


def test_cohen_kappa_basic():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    # 2x2 table [[20, 5], [10, 15]]: po = 0.7, pe = 0.5 -> kappa 0.4
    assert kappa_from_table([[20, 5], [10, 15]]) == pytest.approx(0.4)
    assert kappa_from_table([[10, 2, 0], [2, 10, 2], [0, 2, 10]], "quadratic") > \
        kappa_from_table([[10, 2, 0], [2, 10, 2], [0, 2, 10]])


def test_krippendorff_published_example():
    n = np.nan  # reliability data from Krippendorff (2011), "Computing Krippendorff's alpha-reliability"
    R = np.array([[1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n], [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3],
                  [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n], [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n]])
    assert krippendorff_alpha(R, "nominal") == pytest.approx(0.743, abs=1e-3)
    assert krippendorff_alpha(R, "ordinal") == pytest.approx(0.815, abs=1e-3)
    assert krippendorff_alpha(R, "interval") == pytest.approx(0.849, abs=1e-3)


def test_fleiss_published_example():
    F = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1], [7, 7, 0, 0, 0],
         [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    assert fleiss_kappa(F) == pytest.approx(0.210, abs=1e-3)
    with pytest.raises(ValueError):
        fleiss_kappa([[1, 1], [2, 1]])


def test_kappa_demo_close_to_truth():
    res = registry.get("kappa").execute()
    assert abs(metric(res, "Cohen's kappa") - metric(res, "True kappa")) < 0.1
    with pytest.raises(ValueError):
        registry.get("kappa").execute(params={"col_a": "nobody"})
    with pytest.raises(ValueError):
        registry.get("kappa").execute(params={"order": "a,b"})


def test_multi_rater_finds_sloppy_rater_and_judge_bias():
    res = registry.get("multi_rater").execute()
    rows = next(b for b in res.to_dict()["blocks"] if b.get("title") == "Leave-one-rater-out")["rows"]
    worst = max(rows, key=lambda r: r[3])
    assert worst[0] == "human-4"
    judge = next(r for r in rows if r[0] == "llm-judge")
    assert abs(judge[5] - 0.6) < 0.2
    assert metric(res, "Rank corr") < -0.8


def test_multi_rater_text_labels_need_nominal():
    df = pd.DataFrame({"item_id": [1, 1, 2, 2], "rater": ["a", "b", "a", "b"], "label": ["x", "x", "y", "x"]})
    with pytest.raises(ValueError):
        registry.get("multi_rater").execute(df, {"level": "interval"})
    assert registry.get("multi_rater").execute(df, {"level": "nominal", "judge": ""}).metrics


def test_judge_bias_recovery_over_seeds():
    est = []
    for s in range(8):
        X, y, _, _ = judge_design(SJ.judge_bias_demo(seed=s)["df"])
        est.append(logistic_fit(X, y, 1e-4)[0][:2])
    pos, verb = np.mean(est, 0)
    assert abs(pos - 0.5) < 0.1 and abs(verb - 0.7) < 0.1


def test_judge_bias_unbiased_judge():
    df = SJ.judge_bias_demo(seed=3)["df"].copy()
    rng = np.random.default_rng(0)
    df["winner"] = rng.choice(["first", "second"], len(df))
    X, y, _, _ = judge_design(df)
    beta, se = logistic_fit(X, y, 1e-4)
    assert abs(beta[0]) < 3 * se[0] + 0.05
