"""Scoring tools: parsers and scorers against hand-worked cases and the synthetic ground truth."""
import numpy as np
import pandas as pd
import pytest

from evalkit import registry
from evalkit import synth_scoring as S
from evalkit.core_text import extract_choice, first_letter_naive, normalise, rouge_l, token_f1
from evalkit.core_units import numeric_match
from evalkit.tools.scoring_graded import pass_at_k, rubric_scores
from evalkit.tools.scoring_match import score_exact


def metric(res, label):
    return next(m["value"] for m in res.to_dict()["metrics"] if m["label"].startswith(label))


def test_normalise_and_exact():
    assert normalise("The answer is: The Mitochondrion.") == "mitochondrion"
    assert score_exact(["  MITOCHONDRION. "], ["mitochondrion"], "normalised")[0] == 1
    assert score_exact(["  MITOCHONDRION. "], ["mitochondrion"], "exact")[0] == 0
    assert score_exact(["tRNA"], ["transfer RNA|tRNA"], "normalised")[0] == 1
    assert score_exact(["nucleus or mitochondrion"], ["mitochondrion"], "contains")[0] == 1


def test_exact_demo_against_truth():
    d = S.exact_demo()
    t = d["truth"]["correct"]
    df = d["df"]
    for mode, lo in (("normalised", 0.85), ("contains", 0.93)):
        s = score_exact(df["response"], df["reference"], mode)
        assert np.mean(s == t) >= lo, mode
    assert np.mean(score_exact(df["response"], df["reference"], "exact") == t) < 0.7


@pytest.mark.parametrize("resp,ref,status", [
    ("2500 nM", "2.5 µM", "correct"), ("2.5e-6 M", "2.5 µM", "correct"), ("2.5 x 10^-6 M", "2.5 uM", "correct"),
    ("5 mM", "5 µM", "wrong"), ("0.003 mM/s", "3 µM/s", "correct"), ("10 kDa", "10000 Da", "correct"),
    ("5 nm", "5 nM", "unit mismatch"), ("about 1,500 µL", "1.5 mL", "correct"), ("no idea", "1 s", "no number"),
    ("v = 3.3 µM/s at 5 µM", "3.3 µM/s", "correct"), ("1.2 min", "72 s", "correct"), ("450 Å", "45 nm", "correct"),
])
def test_numeric_match_units(resp, ref, status):
    assert numeric_match(resp, ref)["status"] == status


def test_numeric_tolerance_and_errors():
    assert numeric_match("101", "100", rel_tol=0.02)["status"] == "correct"
    assert numeric_match("103", "100", rel_tol=0.02)["status"] == "wrong"
    assert numeric_match("0.004", "0", abs_tol=0.01)["status"] == "correct"
    assert numeric_match("5", "5 µM", require_unit=True)["status"] == "missing unit"
    with pytest.raises(ValueError):
        numeric_match("5", "none")


def test_numeric_demo_agrees_with_truth():
    res = registry.get("numeric_match").execute()
    assert metric(res, "Agreement with truth") == 1.0
    assert metric(res, "String-match accuracy") < 0.2


@pytest.mark.parametrize("text,letter", [
    ("The answer is (b).", "B"), ("**C**", "C"), ("A. mitochondrion", "A"), ("I think it is (D)", "D"),
    ("Answer: B", "B"), ("A or C", None), ("the answer is a mitochondrion", None), ("\\boxed{C}", "C"),
    ("As noted, the answer is C", "C"), ("", None),
])
def test_extract_choice(text, letter):
    assert extract_choice(text)[0] == letter


def test_naive_extractor_is_biased():
    assert first_letter_naive("DNA aside, the answer is B") == "D"


def test_mc_demo_extraction_accuracy():
    res = registry.get("mc_extract").execute()
    assert metric(res, "Extraction accuracy") >= 0.9
    assert metric(res, "Naive extraction accuracy") < metric(res, "Extraction accuracy") - 0.2


def test_similarity_metrics():
    assert token_f1("the cat sat", "cat sat") == 1.0  # articles removed
    assert token_f1("p q r s", "p q x y") == pytest.approx(0.5)
    assert rouge_l("y x", "x y") == pytest.approx(0.5)
    assert token_f1("y x", "x y") == 1.0
    assert token_f1("", "x") == 0.0
    res = registry.get("text_similarity").execute()
    assert metric(res, "Spearman token_f1") > 0.9


def test_rubric_scores_weights_and_critical():
    df = pd.DataFrame({"item_id": ["1"] * 3, "model": ["m"] * 3, "criterion": ["a", "b", "c"], "met": [1, 0, 1],
                       "weight": [2.0, 1.0, 1.0]})
    assert rubric_scores(df)["score"].iloc[0] == pytest.approx(0.75)
    assert rubric_scores(df, ["b"])["score"].iloc[0] == 0.0
    res = registry.get("rubric_score").execute()
    assert metric(res, "Max error vs truth") < 0.06
    with pytest.raises(ValueError):
        registry.get("rubric_score").execute(params={"critical": "no such criterion"})


def test_pass_at_k_exact_values():
    from math import comb
    assert pass_at_k([5], [1], 1)[0] == pytest.approx(0.2)
    assert pass_at_k([10], [0], 3)[0] == 0.0
    assert pass_at_k([10], [10], 3)[0] == 1.0
    assert pass_at_k([20], [4], 5)[0] == pytest.approx(1 - comb(16, 5) / comb(20, 5))
    with pytest.raises(ValueError):
        pass_at_k([3], [1], 5)


def test_pass_at_k_demo_unbiased():
    res = registry.get("pass_at_k").execute()
    assert metric(res, "Max |unbiased - true|") < 0.03
    assert metric(res, "Mean naive bias") < 0


def test_long_format_pass_at_k():
    df = pd.DataFrame({"item_id": ["p"] * 4, "model": ["m"] * 4, "correct": [1, 0, 0, 0]})
    res = registry.get("pass_at_k").execute(df, {"ks": "1,2"})
    assert res.to_dict()["blocks"][0]["rows"][0][2] == pytest.approx(0.25)


def test_missing_columns_and_empty_input():
    with pytest.raises(ValueError):
        registry.get("exact_match").execute(pd.DataFrame({"item_id": [1], "model": ["m"]}))
    with pytest.raises(ValueError):
        registry.get("numeric_match").execute(pd.DataFrame())
