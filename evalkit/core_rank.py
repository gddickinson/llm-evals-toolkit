"""Rankings from comparisons and item responses: Elo, Bradley-Terry (MM algorithm), and the two-parameter logistic
item response model fitted by penalised joint maximum likelihood."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

ELO_SCALE = 400 / np.log(10)  # Elo points per unit of log-odds strength


def outcomes(df, a="model_a", b="model_b", winner="winner"):
    """Pairwise table -> (model names, index arrays ia, ib, score of A in {1, 0.5, 0}).
    `winner` may be 'a'/'b'/'tie' (or A/B, model_a/model_b, both/draw) or the winning model's name."""
    A, B = df[a].astype(str).to_numpy(), df[b].astype(str).to_numpy()
    W = df[winner].astype(str).str.strip().to_numpy()
    s = np.empty(len(W))
    for k, (x, y, w) in enumerate(zip(A, B, W)):
        lw = w.lower()
        if lw in ("a", "model_a", "first", "1") or w == x:
            s[k] = 1.0
        elif lw in ("b", "model_b", "second", "2") or w == y:
            s[k] = 0.0
        elif lw in ("tie", "draw", "both", "neither", "0.5", "tie (bothbad)"):
            s[k] = 0.5
        else:
            raise ValueError(f"row {k}: winner {w!r} is neither side nor a tie")
    names = sorted(set(A) | set(B))
    ix = {m: i for i, m in enumerate(names)}
    return names, np.array([ix[x] for x in A]), np.array([ix[y] for y in B]), s


def elo(ia, ib, s, n_models, k=16.0, base=1000.0, order=None):
    """Sequential Elo updates in the given order (Elo 1978). Result depends on the order of games."""
    r = np.full(n_models, base)
    for t in (range(len(s)) if order is None else order):
        i, j = ia[t], ib[t]
        e = 1 / (1 + 10 ** ((r[j] - r[i]) / 400))
        r[i] += k * (s[t] - e)
        r[j] -= k * (s[t] - e)
    return r


def bradley_terry(ia, ib, s, n_models, iters=500, tol=1e-10, prior=0.5):
    """Bradley-Terry strengths by the MM algorithm (Hunter 2004). Ties count half a win to each side. A small prior
    (`prior` virtual wins and losses against an average opponent) keeps undefeated models finite.
    Returns log-strengths centred to mean 0 (P(i beats j) = 1 / (1 + exp(beta_j - beta_i)))."""
    wins = np.bincount(ia, weights=s, minlength=n_models) + np.bincount(ib, weights=1 - s, minlength=n_models) + prior
    n_ij = np.zeros((n_models, n_models))
    np.add.at(n_ij, (ia, ib), 1)
    n_ij = n_ij + n_ij.T
    p = np.ones(n_models)
    for _ in range(iters):
        den = (n_ij / (p[:, None] + p[None, :])).sum(1) + 2 * prior / (p + 1)
        new = wins / den
        new /= np.exp(np.mean(np.log(new)))
        if np.max(np.abs(np.log(new) - np.log(p))) < tol:
            p = new
            break
        p = new
    beta = np.log(p)
    return beta - beta.mean()


def bootstrap_bt(ia, ib, s, n_models, n_boot=200, rng=None, conf=0.95):
    """Percentile intervals of BT log-strengths by resampling comparisons with replacement."""
    rng = rng or np.random.default_rng(0)
    B = np.empty((n_boot, n_models))
    for t in range(n_boot):
        idx = rng.integers(0, len(s), len(s))
        B[t] = bradley_terry(ia[idx], ib[idx], s[idx], n_models, iters=200, tol=1e-7)
    return np.quantile(B, (1 - conf) / 2, axis=0), np.quantile(B, (1 + conf) / 2, axis=0), B


# ---- two-parameter logistic IRT ------------------------------------------------------------------------------

def irt_2pl(Y, prior_theta=1.0, prior_loga=0.5, prior_b=2.0, iters=500):
    """Fit P(correct | model j, item i) = 1 / (1 + exp(-a_i (theta_j - b_i))) to a models x items 0/1 matrix
    (np.nan = not answered) by penalised joint maximum likelihood (Gaussian priors on theta, log a and b; L-BFGS).
    Returns dict(theta, a, b, converged). Abilities are standardised (mean 0, sd 1) to fix the scale."""
    Y = np.asarray(Y, float)
    M, N = Y.shape
    obs = ~np.isnan(Y)
    Y0 = np.where(obs, Y, 0.0)
    pc = np.clip(np.nanmean(Y, 0), 0.02, 0.98)
    x0 = np.concatenate([np.zeros(M), np.zeros(N), -np.log(pc / (1 - pc))])

    def f(x):
        th, la, b = x[:M], x[M:M + N], x[M + N:]
        a = np.exp(la)
        z = a[None, :] * (th[:, None] - b[None, :])
        ll = np.where(obs, Y0 * z - np.logaddexp(0, z), 0.0)
        r = np.where(obs, Y0 - 1 / (1 + np.exp(-z)), 0.0)
        g_th = (r * a[None, :]).sum(1) - th / prior_theta ** 2
        g_la = (r * (th[:, None] - b[None, :])).sum(0) * a - la / prior_loga ** 2
        g_b = -(r * a[None, :]).sum(0) - b / prior_b ** 2
        nll = -(ll.sum() - 0.5 * np.sum(th ** 2) / prior_theta ** 2 - 0.5 * np.sum(la ** 2) / prior_loga ** 2
                - 0.5 * np.sum(b ** 2) / prior_b ** 2)
        return nll, -np.concatenate([g_th, g_la, g_b])

    res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": iters})
    th, a, b = res.x[:M], np.exp(res.x[M:M + N]), res.x[M + N:]
    mu, sd = th.mean(), th.std() or 1.0
    return {"theta": (th - mu) / sd, "a": a * sd, "b": (b - mu) / sd, "converged": bool(res.success)}


def point_biserial(Y):
    """Correlation of each item's 0/1 score with the rest-score (total minus that item) across models.
    Negative values flag items that strong models get wrong and weak models get right (often a wrong key)."""
    Y = np.asarray(Y, float)
    Yf = np.where(np.isnan(Y), np.nanmean(Y, 0, keepdims=True), Y)
    tot = Yf.sum(1)
    out = np.full(Y.shape[1], np.nan)
    for i in range(Y.shape[1]):
        x, rest = Yf[:, i], tot - Yf[:, i]
        if x.std() > 0 and rest.std() > 0:
            out[i] = np.corrcoef(x, rest)[0, 1]
    return out
