"""Synthetic 0/1 correctness data with known true accuracies, item difficulty shared between models (which makes
paired outcomes correlated), and passage clusters (items that share a source text)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(60)
_GH_W = _GH_W / _GH_W.sum()


def offset_for(acc, sd):
    """Logit offset mu with E[sigmoid(mu + sd * Z)] = acc, Z ~ N(0, 1) (Gauss-Hermite quadrature)."""
    return brentq(lambda mu: np.sum(_GH_W * expit(mu + sd * _GH_X)) - acc, -20, 20)


def correctness(models: dict, n_items=300, item_sd=1.5, seed=0, clusters=None, cluster_sd=0.0):
    """Long table item_id, model, correct (+ cluster). P(correct) = sigmoid(mu_m - difficulty_i); difficulty =
    cluster effect + item effect. mu_m is set so each model's population accuracy equals its target exactly."""
    rng = np.random.default_rng(seed)
    total_sd = float(np.hypot(item_sd, cluster_sd))
    if clusters:
        g = np.repeat(np.arange(clusters), int(np.ceil(n_items / clusters)))[:n_items]
        diff = rng.normal(0, cluster_sd, clusters)[g] + rng.normal(0, item_sd, n_items)
    else:
        g = None
        diff = rng.normal(0, total_sd, n_items)
    rows = []
    for m, acc in models.items():
        mu = offset_for(acc, total_sd)
        y = rng.random(n_items) < expit(mu - diff)
        for i in range(n_items):
            r = dict(item_id=f"q{i:04d}", model=m, correct=int(y[i]))
            if g is not None:
                r["cluster"] = f"passage{g[i]:03d}"
            rows.append(r)
    return pd.DataFrame(rows)


def ci_demo(seed=0):
    models = {"model-alpha": 0.62, "model-beta": 0.71, "model-gamma": 0.93}
    return {"df": correctness(models, n_items=150, seed=seed), "truth": {"accuracy": models}}


def paired_demo(seed=1):
    models = {"model-alpha": 0.70, "model-beta": 0.76}
    return {"df": correctness(models, n_items=400, item_sd=2.0, seed=seed), "truth": {"accuracy": models}}


def clustered_demo(seed=2, clusters=60, per=5, cluster_sd=1.2, item_sd=0.8):
    models = {"model-alpha": 0.72}
    df = correctness(models, n_items=clusters * per, item_sd=item_sd, seed=seed, clusters=clusters,
                     cluster_sd=cluster_sd)
    return {"df": df, "truth": {"accuracy": models, "clusters": clusters, "per": per, "cluster_sd": cluster_sd,
                                "item_sd": item_sd}}


def simulate_cluster_means(acc, clusters, per, cluster_sd, item_sd, reps=2000, seed=0):
    """Accuracy of `reps` fresh datasets drawn from the clustered generative model (for the true SE)."""
    rng = np.random.default_rng(seed)
    mu = offset_for(acc, float(np.hypot(item_sd, cluster_sd)))
    u = rng.normal(0, cluster_sd, (reps, clusters, 1))
    e = rng.normal(0, item_sd, (reps, clusters, per))
    y = rng.random((reps, clusters, per)) < expit(mu - u - e)
    return y.reshape(reps, -1)


def irt_demo(seed=3, n_models=40, n_items=120, n_broken=6, n_easy=8):
    """Many models (e.g. checkpoints or a leaderboard) x items from a 2PL model with known ability, difficulty and
    discrimination. `n_broken` items have a wrong answer key (their outcomes are flipped: strong models 'fail'),
    `n_easy` items are trivially easy."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 1, n_models)
    a = rng.lognormal(0.2, 0.35, n_items)
    b = rng.normal(0, 1.0, n_items)
    b[:n_easy] = rng.uniform(-4.5, -3.5, n_easy)
    y = rng.random((n_models, n_items)) < expit(a[None, :] * (theta[:, None] - b[None, :]))
    broken = np.arange(n_easy, n_easy + n_broken)
    y[:, broken] = ~y[:, broken]
    rows = [dict(item_id=f"q{i:03d}", model=f"model-{m:02d}", correct=int(y[m, i]))
            for m in range(n_models) for i in range(n_items)]
    return {"df": pd.DataFrame(rows), "truth": {"theta": theta, "a": a, "b": b, "broken": broken,
                                                "easy": np.arange(n_easy)}}
