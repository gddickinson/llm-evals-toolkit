"""Statistics tools: interval formulas, coverage, paired tests, power and clustered errors against simulation."""
import numpy as np
import pandas as pd
import pytest

from evalkit import registry
from evalkit import synth_stats as SS
from evalkit.core_stats import (clopper_pearson, clustered_se, icc_oneway, joint_probs, logistic_fit, mcnemar,
                                naive_se, paired_mde, paired_n, simulate_power, wilson)
from evalkit.tools.statistics_ci import compare_paired, coverage


def metric(res, label):
    return next(m["value"] for m in res.to_dict()["metrics"] if m["label"].startswith(label))


def test_wilson_known_value():
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    lo, hi = wilson(0, 20)
    assert lo == pytest.approx(0, abs=1e-12) and 0.1 < hi < 0.2


def test_clopper_pearson_edges():
    lo, hi = clopper_pearson(0, 10)
    assert lo == 0 and hi == pytest.approx(1 - 0.025 ** (1 / 10), rel=1e-6)


def test_interval_coverage():
    cov = coverage(30, 0.9, reps=3000)
    assert cov["wald"] < 0.9
    assert 0.93 <= cov["wilson"] <= 0.99
    assert cov["clopper-pearson"] >= 0.95


def test_accuracy_ci_demo_runs_with_every_method():
    for m in ("wilson", "clopper-pearson", "bootstrap", "wald"):
        res = registry.get("accuracy_ci").execute(params={"method": m})
        assert 0 < metric(res, "Mean CI width") < 0.3


def test_mcnemar_counts():
    r = mcnemar([1, 1, 0, 0, 1], [1, 0, 1, 0, 0])
    assert (r["a_only"], r["b_only"]) == (2, 1)
    assert r["p_exact"] == pytest.approx(1.0)


def test_paired_compare_demo():
    d = SS.paired_demo()
    W = d["df"].pivot(index="item_id", columns="model", values="correct")
    r = compare_paired(W["model-alpha"].to_numpy(), W["model-beta"].to_numpy())
    true = d["truth"]["accuracy"]["model-alpha"] - d["truth"]["accuracy"]["model-beta"]
    assert r["lo"] <= true <= r["hi"]
    assert (r["hi"] - r["lo"]) < (r["uhi"] - r["ulo"])  # pairing helps when outcomes are correlated
    assert r["corr"] > 0.1


def test_paired_compare_bad_models():
    with pytest.raises(ValueError):
        registry.get("paired_compare").execute(params={"model_a": "nope"})
    one = pd.DataFrame({"item_id": ["a", "b"], "model": ["m", "m"], "correct": [1, 0]})
    with pytest.raises(ValueError):
        registry.get("paired_compare").execute(one)


def test_power_formula_matches_simulation():
    n = paired_n(0.75, 0.05, 0.4)
    sim = simulate_power(n, 0.75, 0.05, 0.4, reps=4000, rng=np.random.default_rng(1))
    assert abs(sim - 0.8) < 0.04
    assert paired_mde(2000, 0.75, 0.4) < paired_mde(500, 0.75, 0.4)
    with pytest.raises(ValueError):
        joint_probs(0.9, 0.95, -0.9)


def test_power_tool_bad_params():
    with pytest.raises(ValueError):
        registry.get("power_analysis").execute(params={"acc_a": 0.98, "delta": 0.05})


def test_clustered_se_properties():
    rng = np.random.default_rng(0)
    x = rng.random(400) < 0.6
    own = np.arange(400)
    assert clustered_se(x, own) == pytest.approx(naive_se(x), rel=0.01)
    assert np.isnan(clustered_se(x, np.zeros(400)))


def test_clustered_demo_coverage():
    res = registry.get("clustered_se").execute()
    assert metric(res, "Design effect") > 1.3
    assert metric(res, "Clustered CI coverage") > metric(res, "Naive CI coverage")
    assert abs(metric(res, "Clustered CI coverage") - 0.95) < 0.03
    d = SS.clustered_demo()
    assert 0.1 < icc_oneway(d["df"]["correct"], d["df"]["cluster"]) < 0.5


def test_logistic_fit_recovers_coefficients():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(5000), rng.normal(size=5000)])
    y = rng.random(5000) < 1 / (1 + np.exp(-(X @ [0.5, -1.2])))
    beta, se = logistic_fit(X, y)
    assert np.allclose(beta, [0.5, -1.2], atol=4 * se.max())
