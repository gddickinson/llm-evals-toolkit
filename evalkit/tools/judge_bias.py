"""Judge bias tool: position bias and verbosity (length) bias of a pairwise LLM judge, estimated jointly with the
models' true strengths by logistic regression, plus swap consistency."""
from __future__ import annotations

import numpy as np

from .. import synth_judges as SJ
from ..core_stats import logistic_fit, wilson
from ..frames import unpack
from ..registry import Param, Tool, register
from ..results import Result

COLS = ["model_first", "model_second", "winner"]


def judge_design(df, use_length=True):
    """Design matrix for P(first wins) = sigmoid(position + beta * log2(len_first/len_second) + s_first - s_second).
    Model strengths use the last model as reference (s = 0). Ties are dropped. Returns X, y, names, kept rows."""
    w = df["winner"].astype(str).str.strip().str.lower()
    f, s = df["model_first"].astype(str), df["model_second"].astype(str)
    y = np.where((w == "first") | (w == "a") | (w == f.str.lower()), 1.0,
                 np.where((w == "second") | (w == "b") | (w == s.str.lower()), 0.0, np.nan))
    keep = ~np.isnan(y)
    names = sorted(set(f) | set(s))
    ix = {m: k for k, m in enumerate(names)}
    M = np.zeros((len(df), len(names)))
    M[np.arange(len(df)), [ix[m] for m in f]] += 1
    M[np.arange(len(df)), [ix[m] for m in s]] -= 1
    cols = [np.ones(len(df))]
    if use_length:
        lr = np.log2(df["len_first"].astype(float).to_numpy() / df["len_second"].astype(float).to_numpy())
        if not np.all(np.isfinite(lr)):
            raise ValueError("lengths must be positive numbers")
        cols.append(lr)
    X = np.column_stack(cols + [M[:, :-1]])
    return X[keep], y[keep], names, keep


def swap_consistency(df):
    """For item pairs judged in both orders: share where the same MODEL won both times."""
    d = df.assign(win=np.where(df["winner"].astype(str).str.lower().isin(["first", "a"]), df["model_first"],
                               np.where(df["winner"].astype(str).str.lower().isin(["second", "b"]),
                                        df["model_second"], df["winner"])))
    g = d.groupby("item_id")
    same, total = 0, 0
    for _, x in g:
        if len(x) == 2 and x["model_first"].iloc[0] == x["model_second"].iloc[1]:
            total += 1
            same += x["win"].iloc[0] == x["win"].iloc[1]
    return (same / total if total else float("nan")), total


def _bias_run(data, use_length):
    df, truth = unpack(data)
    miss = [c for c in COLS + ["item_id"] if c not in df.columns]
    if miss:
        raise ValueError(f"missing column(s) {miss}")
    has_len = use_length and {"len_first", "len_second"} <= set(df.columns)
    X, y, names, keep = judge_design(df, has_len)
    if len(y) < 10:
        raise ValueError("need at least 10 non-tie judgements")
    beta, se = logistic_fit(X, y, l2=1e-4)
    res = Result(title="Pairwise judge bias")
    k, n = int(y.sum()), len(y)
    lo, hi = wilson(k, n)
    res.metric("First answer wins", k / n, help=f"Raw share of non-tie judgements won by the first-shown answer "
               f"(95% CI {float(lo):.3f}-{float(hi):.3f}). 0.5 = no raw position effect.")
    res.metric("Position bias (logit)", float(beta[0]), help=f"Extra log-odds for the first-shown answer after "
               f"accounting for model strength and length (SE {se[0]:.3f}). 0 = unbiased.")
    res.metric("Position bias as win prob.", float(1 / (1 + np.exp(-beta[0]))),
               help="Chance the first answer wins between two equally good, equally long answers.")
    if has_len:
        res.metric("Verbosity bias (logit per doubling)", float(beta[1]),
                   help=f"Extra log-odds when the first answer is twice as long as the second (SE {se[1]:.3f}). "
                        "0 = length does not sway the judge.")
    sc, npairs = swap_consistency(df)
    res.metric("Swap consistency", sc, help=f"Of {npairs} pairs judged in both orders, the share where the same "
               "model won both times. An unbiased, consistent judge scores near 1.")
    if "position" in truth:
        res.metric("True position / verbosity (sim)", f"{truth['position']:+.2f} / {truth['verbosity']:+.2f}",
                   help="The biases built into the simulated judge.")
    off = 2 if has_len else 1
    strengths = np.r_[beta[off:], 0.0]
    strengths -= strengths.mean()
    rows = [[m, round(float(v), 3)] + ([round(truth["strength"][m] - np.mean(list(truth["strength"].values())), 3)]
                                       if "strength" in truth else []) for m, v in zip(names, strengths)]
    res.table("Model strengths with biases removed (log-odds, centred)", ["model", "estimate"] +
              (["true (sim)"] if "strength" in truth else []), rows)
    if has_len:
        lr = X[:, 1]
        edges = np.quantile(lr, np.linspace(0, 1, 9))
        b = np.clip(np.searchsorted(edges, lr, side="right") - 1, 0, 7)
        xs = [lr[b == q].mean() for q in range(8) if np.any(b == q)]
        ys = [y[b == q].mean() for q in range(8) if np.any(b == q)]
        grid = np.linspace(lr.min(), lr.max(), 50)
        res.plot("Win rate of the first answer vs relative length", [
            {"name": "observed (octiles)", "x": xs, "y": ys, "kind": "scatter"},
            {"name": "fitted, equal models", "x": grid, "y": 1 / (1 + np.exp(-(beta[0] + beta[1] * grid))),
             "kind": "line"},
            {"name": "no bias", "x": [grid[0], grid[-1]], "y": [0.5, 0.5], "kind": "line", "dash": True}],
            xlabel="log2(length of first / length of second)", ylabel="P(first wins)")
    res.table("Coefficients", ["term", "estimate", "SE"],
              [[t, round(float(b_), 4), round(float(s_), 4)] for t, b_, s_ in
               zip(["position"] + (["log2 length ratio"] if has_len else []) + [f"strength {m}" for m in names[:-1]],
                   beta, se)])
    res.note("Mitigations: judge every pair in both orders and average; tell the judge to ignore length, or "
             "compare answers of similar length; report length-controlled win rates.")
    return res


register(Tool(
    id="judge_bias", title="Judge position and verbosity bias", area="Judges & agreement", level="advanced",
    summary="Does a pairwise LLM judge prefer the first answer, or the longer one? Joint logistic model of position, "
            "length and model strength, plus swap consistency.",
    help="""**What it does.** Estimates how much a pairwise judge's verdicts depend on *where* an answer is shown and
*how long* it is, separately from how good the models really are.

**When to use it.** Before using pairwise LLM-judge win rates (arena-style comparisons, A/B tests of prompts),
and whenever a model "improves" by becoming more verbose.

**How it works.** For each non-tie judgement, `P(first wins) = sigmoid(b0 + b1 * log2(len_first / len_second) +
s_first - s_second)`: b0 is the position bias, b1 the verbosity bias (per doubling of relative length), s are
Bradley-Terry strengths of the models (one fixed at 0). Fitted by maximum likelihood (Newton/IRLS) with standard
errors. *Swap consistency*: when the same pair is judged in both orders, how often the same model wins.

**Pitfalls.** If better models also write longer answers, length and quality are confounded; the model terms
absorb average differences but not within-model ones. Lengths in tokens or characters both work (the ratio is
what matters). Ties are dropped.

**On the demo data.** Six models with known strengths; a simulated judge with position bias +0.5 logit and
verbosity bias +0.7 logit per doubling; half the 500 pairs judged in both orders.""",
    input_kind="jsonl", run=_bias_run, demo=SJ.judge_bias_demo,
    input_help="JSONL or CSV, one row per judgement: `item_id`, `model_first`, `model_second` (as shown to the "
               "judge), `winner` (first / second / tie, or a model name), optional `len_first`, `len_second`.",
    params=[Param("use_length", "Model length effect", "bool", True, "Include the log length ratio in the model "
                  "(needs len_first and len_second columns).")],
    references=["Zheng L et al. (2023) Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS 2023 "
                "Datasets and Benchmarks.",
                "Wang P et al. (2024) Large language models are not fair evaluators. ACL 2024.",
                "Dubois Y, Galambosi B, Liang P, Hashimoto TB (2024) Length-controlled AlpacaEval: a simple way to "
                "debias automatic evaluators. arXiv:2404.04475."],
    tags=["position bias", "verbosity", "LLM judge", "pairwise"],
))

