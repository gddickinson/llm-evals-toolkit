"""Calibration and selective prediction: reliability bins, expected calibration error, Brier score and its Murphy
decomposition, Platt-style recalibration fit, risk-coverage curves and AURC, AUROC of confidence for correctness."""
from __future__ import annotations

import numpy as np

from .core_stats import logistic_fit


def bins(conf, n_bins=10, scheme="equal-width"):
    """Bin index per prediction. equal-width: [0, 1/B), ...; equal-mass: quantile bins with ~equal counts."""
    conf = np.asarray(conf, float)
    if scheme == "equal-mass":
        edges = np.unique(np.quantile(conf, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 2:
            return np.zeros(len(conf), int), np.array([0.0, 1.0])
        return np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, len(edges) - 2), edges
    edges = np.linspace(0, 1, n_bins + 1)
    return np.clip((conf * n_bins).astype(int), 0, n_bins - 1), edges


def reliability(conf, correct, n_bins=10, scheme="equal-width"):
    """Per non-empty bin: (mean confidence, accuracy, count). ECE = sum_b (n_b/n) |acc_b - conf_b| (Naeini 2015;
    Guo et al. 2017); MCE = max_b |acc_b - conf_b|."""
    conf, y = np.asarray(conf, float), np.asarray(correct, float)
    b, _ = bins(conf, n_bins, scheme)
    K = b.max() + 1 if len(b) else 0
    cnt = np.bincount(b, minlength=K)
    keep = cnt > 0
    mc = np.bincount(b, weights=conf, minlength=K)[keep] / cnt[keep]
    acc = np.bincount(b, weights=y, minlength=K)[keep] / cnt[keep]
    n = cnt[keep]
    gap = np.abs(acc - mc)
    return {"conf": mc, "acc": acc, "n": n, "ece": float(np.sum(n * gap) / n.sum()), "mce": float(gap.max())}


def brier(conf, correct):
    conf, y = np.asarray(conf, float), np.asarray(correct, float)
    return float(np.mean((conf - y) ** 2))


def murphy(conf, correct, n_bins=10):
    """Brier ~= reliability - resolution + uncertainty (Murphy 1973), on equal-width bins (exact when confidences
    take only the bin values)."""
    conf, y = np.asarray(conf, float), np.asarray(correct, float)
    b, _ = bins(conf, n_bins)
    K = n_bins
    cnt = np.bincount(b, minlength=K)
    keep = cnt > 0
    ybar = y.mean()
    fk = np.bincount(b, weights=conf, minlength=K)[keep] / cnt[keep]
    ok = np.bincount(b, weights=y, minlength=K)[keep] / cnt[keep]
    w = cnt[keep] / len(y)
    return {"reliability": float(np.sum(w * (fk - ok) ** 2)), "resolution": float(np.sum(w * (ok - ybar) ** 2)),
            "uncertainty": float(ybar * (1 - ybar))}


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def recalibration_fit(conf, correct):
    """Fit P(correct) = sigmoid(slope * logit(conf) + intercept). slope < 1: overconfident; slope > 1: under-
    confident; intercept shifts the whole curve (Platt 1999; Cox 1958 calibration slope)."""
    X = np.column_stack([np.ones(len(conf)), logit(conf)])
    beta, se = logistic_fit(X, np.asarray(correct, float))
    return {"intercept": float(beta[0]), "slope": float(beta[1]), "se_intercept": float(se[0]),
            "se_slope": float(se[1])}


def risk_coverage(conf, correct):
    """Sort by confidence (high first); at each coverage k/n the selective risk is the error rate of the k kept.
    Returns coverage, risk, threshold arrays (ties in confidence are kept together)."""
    conf, y = np.asarray(conf, float), np.asarray(correct, float)
    o = np.argsort(-conf, kind="stable")
    c, e = conf[o], 1 - y[o]
    k = np.arange(1, len(c) + 1)
    risk = np.cumsum(e) / k
    last = np.r_[c[1:] != c[:-1], True]  # only cut between different confidence values
    return k[last] / len(c), risk[last], c[last]


def aurc(conf, correct):
    """Area under the risk-coverage curve (mean selective risk over coverages; lower is better), and E-AURC = AURC
    minus the AURC of an oracle that ranks every error last (Geifman et al. 2019)."""
    cov, risk, _ = risk_coverage(conf, correct)
    w = np.diff(np.r_[0, cov])
    a = float(np.sum(w * risk))
    y = np.asarray(correct, float)
    n, err = len(y), int(np.round(np.sum(1 - y)))
    k = np.arange(1, n + 1)
    oracle = np.maximum(0, k - (n - err)) / k
    a_or = float(np.mean(oracle))
    return a, a - a_or


def selective_at(conf, correct, coverage):
    """Accuracy of the most confident `coverage` fraction of answers (abstain on the rest)."""
    conf, y = np.asarray(conf, float), np.asarray(correct, float)
    k = max(1, int(round(coverage * len(y))))
    o = np.argsort(-conf, kind="stable")[:k]
    return float(y[o].mean()), float(np.sort(conf)[::-1][k - 1])


def auroc(score, label):
    """Probability that a random correct answer has higher confidence than a random wrong one (ties count half)."""
    from scipy.stats import rankdata
    s, y = np.asarray(score, float), np.asarray(label, float) > 0.5
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
