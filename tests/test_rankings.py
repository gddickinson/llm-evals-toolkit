"""Rankings: Bradley-Terry / Elo recover known strengths; 2PL IRT recovers abilities and flags broken items."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from evalkit import registry
from evalkit import synth_judges as SJ
from evalkit import synth_stats as SS
from evalkit.core_rank import bradley_terry, elo, irt_2pl, outcomes, point_biserial


def metric(res, label):
    return next(m["value"] for m in res.to_dict()["metrics"] if m["label"].startswith(label))


def test_outcomes_parsing():
    df = pd.DataFrame({"model_a": ["x", "x", "y"], "model_b": ["y", "z", "z"], "winner": ["a", "tie", "z"]})
    names, ia, ib, s = outcomes(df)
    assert names == ["x", "y", "z"] and list(s) == [1.0, 0.5, 0.0]
    with pytest.raises(ValueError):
        outcomes(df.assign(winner=["a", "b", "q"]))


def test_bradley_terry_recovers_strengths():
    d = SJ.pairwise_demo(n=4000, seed=5, tie_rate=0.0)  # random ties shrink BT strengths
    names, ia, ib, s = outcomes(d["df"])
    bt = bradley_terry(ia, ib, s, len(names))
    ts = np.array([d["truth"]["strength"][n] for n in names])
    assert np.max(np.abs(bt - (ts - ts.mean()))) < 0.15
    assert spearmanr(bt, ts).statistic == 1.0
    r = elo(ia, ib, s, len(names), 8)
    assert spearmanr(r, ts).statistic > 0.9


def test_elo_tool_demo():
    res = registry.get("elo_bt").execute()
    assert metric(res, "Spearman BT") == 1.0
    assert metric(res, "Max BT error") < 60
    assert metric(res, "Truth inside CI") in ("5/6", "6/6")


def test_irt_recovers_parameters_and_flags_broken():
    res = registry.get("irt_2pl").execute()
    assert metric(res, "Corr. ability") > 0.95
    assert metric(res, "Corr. difficulty") > 0.85
    found = int(metric(res, "Broken items found").split("/")[0])
    assert found >= 5


def test_point_biserial_sign():
    d = SS.irt_demo()
    Y = d["df"].pivot(index="model", columns="item_id", values="correct").to_numpy(float)
    pb = point_biserial(Y)
    assert np.all(pb[d["truth"]["broken"]] < 0)


def test_irt_needs_enough_models():
    df = pd.DataFrame({"item_id": ["a", "b"] * 2, "model": ["m1", "m1", "m2", "m2"], "correct": [1, 0, 1, 1]})
    with pytest.raises(ValueError):
        registry.get("irt_2pl").execute(df)
    fit = irt_2pl(np.array([[1, 0, 1, np.nan], [1, 1, 0, 1], [0, 0, 0, 1], [1, 1, 1, 1], [0, 1, 0, 0]], float))
    assert np.isfinite(fit["theta"]).all()
