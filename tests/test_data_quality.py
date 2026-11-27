"""Robustness and data quality: Cochran's Q, sensitivity spread, contamination and eval-set QC on planted problems."""
import numpy as np
import pandas as pd
import pytest

from evalkit import registry
from evalkit.core_text import jaccard, minhash, near_duplicate_pairs, shingles
from evalkit.tools.data_quality import cochran_q, overlap_scores, sensitivity


def metric(res, label):
    return next(m["value"] for m in res.to_dict()["metrics"] if m["label"].startswith(label))


def test_cochran_q():
    X = np.array([[1, 1, 1], [1, 1, 1], [0, 0, 0]])
    assert cochran_q(X) == (0.0, 1.0)
    rng = np.random.default_rng(0)
    Y = (rng.random((300, 3)) < [0.3, 0.5, 0.8]).astype(float)
    assert cochran_q(Y)[1] < 1e-6


def test_sensitivity_no_effect_gives_small_corrected_sd():
    rng = np.random.default_rng(1)
    p = rng.random(400)[:, None]
    X = (rng.random((400, 6)) < p).astype(float)
    assert sensitivity(X)["sd_corrected"] < 0.015


def test_prompt_sensitivity_demo():
    res = registry.get("prompt_sensitivity").execute()
    assert metric(res, "Max |corrected SD - true SD|") < 0.04


def test_minhash_estimates_jaccard():
    a, b = shingles("the quick brown fox jumps over the lazy dog"), shingles("the quick brown fox jumped over a dog")
    sig = minhash([a, b], n_perm=512)
    assert abs(np.mean(sig[0] == sig[1]) - jaccard(a, b)) < 0.08
    pairs = near_duplicate_pairs(["alpha beta gamma delta", "alpha beta gamma delta!", "zzz yyy"], 0.8)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]


def test_overlap_scores_verbatim():
    frac, span = overlap_scores(["one two three four five six"], ["x y one two three four five six z"], 3)
    assert frac[0] == 1.0 and span[0] == 6
    frac, _ = overlap_scores(["one two"], ["nothing here"], 5)
    assert frac[0] == 0.0


def test_contamination_demo():
    res = registry.get("contamination").execute()
    assert metric(res, "Recall (planted)") >= 0.85
    assert metric(res, "Precision") >= 0.9
    with pytest.raises(ValueError):
        registry.get("contamination").execute(pd.DataFrame({"kind": ["item"], "text": ["x"]}))


def test_eval_set_qc_demo():
    res = registry.get("eval_set_qc").execute()
    assert metric(res, "Duplicate recall") == 1.0
    assert metric(res, "Conflict recall") == 1.0
    assert metric(res, "Missing question/answer") == 3
    assert metric(res, "Answer-letter balance p") < 0.05
