"""Statistics for eval scores: binomial confidence intervals, paired tests, power, clustered errors, logistic fits.

Pure numpy/scipy functions (no Result objects) so they can be imported and tested on their own.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def z_of(conf: float) -> float:
    return float(stats.norm.ppf(0.5 + conf / 2))


# ---- one proportion -------------------------------------------------------------------------------------------

def wilson(k, n, conf=0.95):
    """Wilson score interval for k successes in n trials (Wilson 1927). Works at k=0 and k=n."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    z = z_of(conf)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def wald(k, n, conf=0.95):
    """Normal-approximation interval p +- z sqrt(p(1-p)/n): collapses to zero width at p=0 or 1 (shown for contrast)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    h = z_of(conf) * np.sqrt(p * (1 - p) / n)
    return p - h, p + h


def clopper_pearson(k, n, conf=0.95):
    """Exact (conservative) interval from beta quantiles (Clopper & Pearson 1934)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    a = 1 - conf
    lo = np.where(k > 0, stats.beta.ppf(a / 2, np.maximum(k, 1e-12), n - k + 1), 0.0)
    hi = np.where(k < n, stats.beta.ppf(1 - a / 2, k + 1, np.maximum(n - k, 1e-12)), 1.0)
    return lo, hi


def bootstrap_mean_ci(x, conf=0.95, n_boot=2000, rng=None):
    """Percentile bootstrap interval of the mean of x (resampling items with replacement)."""
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(axis=1)
    return tuple(np.quantile(m, [(1 - conf) / 2, (1 + conf) / 2]))


def ci(x, method="wilson", conf=0.95, n_boot=2000, rng=None):
    """Interval for the mean accuracy of 0/1 (or partial-credit) scores x by the named method."""
    x = np.asarray(x, float)
    n, k = len(x), float(np.sum(x))
    if n == 0:
        return np.nan, np.nan
    if method == "bootstrap":
        return bootstrap_mean_ci(x, conf, n_boot, rng)
    f = {"wilson": wilson, "wald": wald, "clopper-pearson": clopper_pearson}[method]
    lo, hi = f(k, n, conf)
    return float(lo), float(hi)


# ---- paired comparison ----------------------------------------------------------------------------------------

def mcnemar(xa, xb):
    """McNemar test on paired 0/1 scores. Returns dict with discordant counts, exact and chi-square p-values."""
    xa, xb = np.asarray(xa) > 0.5, np.asarray(xb) > 0.5
    b = int(np.sum(xa & ~xb))  # A right, B wrong
    c = int(np.sum(~xa & xb))
    n = b + c
    p_exact = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))
    chi2 = 0.0 if n == 0 else (abs(b - c) - 1) ** 2 / n
    return {"a_only": b, "b_only": c, "p_exact": p_exact, "chi2": chi2, "p_chi2": float(stats.chi2.sf(chi2, 1))}


def paired_bootstrap(xa, xb, conf=0.95, n_boot=2000, rng=None):
    """CI for mean(xa) - mean(xb) resampling ITEMS (both models keep the same items)."""
    d = np.asarray(xa, float) - np.asarray(xb, float)
    return bootstrap_mean_ci(d, conf, n_boot, rng)


def permutation_paired(xa, xb, n_perm=5000, rng=None):
    """Two-sided sign-flip permutation p-value for the mean paired difference (swap model labels within items)."""
    rng = rng or np.random.default_rng(0)
    d = np.asarray(xa, float) - np.asarray(xb, float)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((1 + np.sum(null >= obs - 1e-12)) / (n_perm + 1))


def unpaired_diff_ci(xa, xb, conf=0.95):
    """Two-sample normal interval that ignores pairing (wider when the models succeed on the same items)."""
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    d = xa.mean() - xb.mean()
    se = np.sqrt(xa.var(ddof=1) / len(xa) + xb.var(ddof=1) / len(xb))
    return d - z_of(conf) * se, d + z_of(conf) * se


# ---- power and sample size for a paired comparison ------------------------------------------------------------

def joint_probs(pa, pb, rho):
    """Cell probabilities (p11, p10, p01, p00) for two 0/1 outcomes with phi correlation rho; error if impossible."""
    p11 = pa * pb + rho * np.sqrt(pa * (1 - pa) * pb * (1 - pb))
    p10, p01 = pa - p11, pb - p11
    p00 = 1 - p11 - p10 - p01
    cells = np.array([p11, p10, p01, p00])
    if np.any(cells < -1e-12):
        raise ValueError("this correlation is impossible for these accuracies (a cell probability is negative)")
    return tuple(np.clip(cells, 0, 1))


def paired_power(n, pa, delta, rho, alpha=0.05):
    """Normal-approximation power of a two-sided paired test of accuracy difference `delta` with n items."""
    _, p10, p01, _ = joint_probs(pa, pa + delta, rho)
    var = p10 + p01 - (p10 - p01) ** 2  # variance of one item's difference d in {-1, 0, 1}
    if var <= 0:
        return 1.0
    z = abs(delta) * np.sqrt(np.asarray(n, float)) / np.sqrt(var)
    za = z_of(1 - alpha)
    return stats.norm.cdf(z - za) + stats.norm.cdf(-z - za)


def paired_n(pa, delta, rho, alpha=0.05, power=0.8):
    """Items needed to detect `delta` with the given power (normal approximation)."""
    _, p10, p01, _ = joint_probs(pa, pa + delta, rho)
    var = p10 + p01 - (p10 - p01) ** 2
    return int(np.ceil((z_of(1 - alpha) + stats.norm.ppf(power)) ** 2 * var / delta ** 2))


def unpaired_n(pa, delta, alpha=0.05, power=0.8):
    """Items per model if the comparison ignored pairing (two independent proportions)."""
    pb = pa + delta
    var = pa * (1 - pa) + pb * (1 - pb)
    return int(np.ceil((z_of(1 - alpha) + stats.norm.ppf(power)) ** 2 * var / delta ** 2))


def _power_grid(n, pa, d, rho, alpha):
    """Vectorised paired power over an array of differences d; nan where rho is impossible for (pa, pa + d)."""
    pb = pa + d
    p11 = pa * pb + rho * np.sqrt(pa * (1 - pa) * pb * (1 - pb))
    p10, p01 = pa - p11, pb - p11
    var = p10 + p01 - (p10 - p01) ** 2
    z = np.abs(d) * np.sqrt(n) / np.sqrt(np.maximum(var, 1e-300))
    za = z_of(1 - alpha)
    out = stats.norm.cdf(z - za) + stats.norm.cdf(-z - za)
    return np.where((p10 < -1e-12) | (p01 < -1e-12) | (1 - p11 - p10 - p01 < -1e-12), np.nan, out)


def paired_mde(n, pa, rho, alpha=0.05, power=0.8):
    """Smallest positive difference detectable with n items: scan feasible differences (those for which the
    correlation rho is possible), then refine the crossing of the target power by bisection."""
    grid = np.linspace(1e-4, 1 - pa - 1e-6, 2000)
    vals = _power_grid(n, pa, grid, rho, alpha)
    hit = np.nonzero(vals >= power)[0]
    if len(hit) == 0:
        return float("nan")
    k = hit[0]
    if k == 0 or not np.isfinite(vals[k - 1]):
        return float(grid[k])
    lo, hi = grid[k - 1], grid[k]
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _power_grid(n, pa, np.array([mid]), rho, alpha)[0] < power else (lo, mid)
    return float(hi)


def simulate_power(n, pa, delta, rho, alpha=0.05, reps=2000, rng=None):
    """Monte-Carlo power of the exact McNemar test: draw paired outcomes from the joint cell probabilities."""
    rng = rng or np.random.default_rng(0)
    cells = joint_probs(pa, pa + delta, rho)
    counts = rng.multinomial(int(n), cells, size=reps)
    b, c = counts[:, 1], counts[:, 2]
    m = b + c
    p = np.where(m > 0, np.minimum(1, 2 * stats.binom.cdf(np.minimum(b, c), np.maximum(m, 1), 0.5)), 1.0)
    return float(np.mean(p < alpha))


# ---- clustered standard errors --------------------------------------------------------------------------------

def clustered_se(x, clusters):
    """Cluster-robust SE of the mean of x: sqrt(G/(G-1) * sum_g (sum_{i in g} (x_i - mean))^2) / n (Liang & Zeger)."""
    x = np.asarray(x, float)
    _, g = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    G, n = g.max() + 1, len(x)
    if G < 2:
        return float("nan")
    s = np.bincount(g, weights=x - x.mean(), minlength=G)
    return float(np.sqrt(G / (G - 1) * np.sum(s ** 2)) / n)


def naive_se(x):
    x = np.asarray(x, float)
    return float(np.sqrt(x.var(ddof=1) / len(x))) if len(x) > 1 else float("nan")


def icc_oneway(x, clusters):
    """ANOVA estimate of the intra-cluster correlation (share of variance between clusters), unbalanced form."""
    x = np.asarray(x, float)
    _, g = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    G, n = g.max() + 1, len(x)
    if G < 2 or n <= G:
        return float("nan")
    sizes = np.bincount(g)
    means = np.bincount(g, weights=x) / sizes
    msb = np.sum(sizes * (means - x.mean()) ** 2) / (G - 1)
    msw = np.sum((x - means[g]) ** 2) / (n - G)
    n0 = (n - np.sum(sizes ** 2) / n) / (G - 1)
    den = msb + (n0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else float("nan")


# ---- logistic regression (Newton / IRLS) ----------------------------------------------------------------------

def logistic_fit(X, y, l2=1e-6, iters=50):
    """Maximum-likelihood logistic regression with a tiny ridge; returns (beta, standard errors)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        w = p * (1 - p)
        H = X.T @ (X * w[:, None]) + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - l2 * beta)
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(X.shape[1])
    se = np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None))
    return beta, se
