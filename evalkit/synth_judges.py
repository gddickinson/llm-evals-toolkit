"""Synthetic judgement data: an LLM judge vs human labels (known confusion matrix), several raters with known noise
and bias, pairwise preferences with known model strengths, and a biased pairwise judge (position and verbosity)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

LABELS = ["incorrect", "partial", "correct"]
PREVALENCE = np.array([0.3, 0.2, 0.5])
# rows: human label, columns: judge label (a lenient judge: 'partial' often becomes 'correct')
JUDGE_CONFUSION = np.array([[0.85, 0.10, 0.05],
                            [0.15, 0.50, 0.35],
                            [0.03, 0.05, 0.92]])


def kappa_demo(seed=0, n=300):
    rng = np.random.default_rng(seed)
    h = rng.choice(3, n, p=PREVALENCE)
    j = np.array([rng.choice(3, p=JUDGE_CONFUSION[k]) for k in h])
    from .core_agree import kappa_from_table
    joint = PREVALENCE[:, None] * JUDGE_CONFUSION
    df = pd.DataFrame({"item_id": [f"r{i:04d}" for i in range(n)], "human": np.array(LABELS)[h],
                       "judge": np.array(LABELS)[j]})
    return {"df": df, "truth": {"kappa": kappa_from_table(joint), "kappa_quadratic": kappa_from_table(joint,
                                                                                                    "quadratic"),
                                "joint": joint}}


RATERS = {"human-1": (0.5, 0.0), "human-2": (0.6, 0.0), "human-3": (0.7, 0.0), "human-4": (1.3, 0.0),
          "llm-judge": (0.55, 0.6)}  # (noise SD, bias) on a 1-5 quality scale


def raters_demo(seed=0, n=120, p_missing=0.1):
    """Quality ratings 1-5 of n answers by four humans and an LLM judge (known noise SD and bias per rater)."""
    rng = np.random.default_rng(seed)
    q = rng.normal(3.0, 1.0, n)
    rows = []
    for r, (sd, bias) in RATERS.items():
        x = np.clip(np.round(q + bias + rng.normal(0, sd, n)), 1, 5)
        for i in range(n):
            if rng.random() >= p_missing:
                rows.append(dict(item_id=f"ans{i:03d}", rater=r, label=int(x[i])))
    return {"df": pd.DataFrame(rows), "truth": {"raters": RATERS}}


STRENGTHS = {"model-alpha": -1.0, "model-beta": -0.4, "model-gamma": 0.0, "model-delta": 0.3, "model-eps": 0.7,
             "model-zeta": 1.2}


def pairwise_demo(seed=0, n=1500, tie_rate=0.08):
    """Pairwise preferences between six models with known Bradley-Terry log-strengths."""
    rng = np.random.default_rng(seed)
    names = list(STRENGTHS)
    s = np.array(list(STRENGTHS.values()))
    rows = []
    for t in range(n):
        i, j = rng.choice(len(names), 2, replace=False)
        if rng.random() < tie_rate:
            w = "tie"
        else:
            w = "a" if rng.random() < expit(s[i] - s[j]) else "b"
        rows.append(dict(model_a=names[i], model_b=names[j], winner=w))
    return {"df": pd.DataFrame(rows), "truth": {"strength": STRENGTHS}}


JUDGE_BIAS = {"position": 0.5, "verbosity": 0.7}  # logit bonus for the first-shown answer; per doubling of length


def judge_bias_demo(seed=0, n_items=500, p_swap=0.5):
    """A pairwise LLM judge with a position bias (prefers the first answer) and a verbosity bias (prefers the
    longer answer), on top of true model strengths. A share of item pairs is judged twice in swapped order."""
    rng = np.random.default_rng(seed)
    names = list(STRENGTHS)
    s = np.array(list(STRENGTHS.values()))
    rows = []
    for it in range(n_items):
        i, j = rng.choice(len(names), 2, replace=False)
        li, lj = (int(x) for x in rng.lognormal(np.log(180), 0.5, 2))
        orders = [(i, j, li, lj), (j, i, lj, li)] if rng.random() < p_swap else [
            (i, j, li, lj) if rng.random() < 0.5 else (j, i, lj, li)]
        for f, sd, lf, ls in orders:
            z = s[f] - s[sd] + JUDGE_BIAS["position"] + JUDGE_BIAS["verbosity"] * np.log2(lf / ls)
            rows.append(dict(item_id=f"pair{it:04d}", model_first=names[f], model_second=names[sd], len_first=lf,
                             len_second=ls, winner="first" if rng.random() < expit(z) else "second"))
    return {"df": pd.DataFrame(rows), "truth": {**JUDGE_BIAS, "strength": STRENGTHS}}
