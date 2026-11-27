"""Inter-rater agreement: confusion matrix, Cohen's kappa (unweighted / linear / quadratic), Fleiss' kappa and
Krippendorff's alpha (nominal, ordinal, interval; missing ratings allowed)."""
from __future__ import annotations

import numpy as np


def confusion(a, b, labels=None):
    """Counts matrix C[i, j] = items rater A put in labels[i] and rater B in labels[j]."""
    a, b = np.asarray(a).astype(str), np.asarray(b).astype(str)
    labels = list(labels) if labels is not None else sorted(set(a) | set(b), key=_sort_key)
    ix = {lab: k for k, lab in enumerate(labels)}
    C = np.zeros((len(labels), len(labels)), int)
    for x, y in zip(a, b):
        if x in ix and y in ix:
            C[ix[x], ix[y]] += 1
    return C, labels


def _sort_key(v):
    try:
        return (0, float(v), "")
    except ValueError:
        return (1, 0.0, v)


def kappa_from_table(P, weights="none"):
    """Cohen's kappa from a joint table (counts or probabilities). weights: none | linear | quadratic (ordinal)."""
    P = np.asarray(P, float)
    P = P / P.sum()
    k = P.shape[0]
    i, j = np.indices((k, k))
    if weights == "linear":
        W = np.abs(i - j) / max(k - 1, 1)
    elif weights == "quadratic":
        W = ((i - j) / max(k - 1, 1)) ** 2
    else:
        W = (i != j).astype(float)
    E = np.outer(P.sum(1), P.sum(0))
    de = np.sum(W * E)
    return float(1 - np.sum(W * P) / de) if de > 0 else float("nan")


def cohen_kappa(a, b, weights="none", labels=None):
    C, _ = confusion(a, b, labels)
    return kappa_from_table(C, weights)


def fleiss_kappa(counts):
    """Fleiss' kappa from an items x categories matrix of rating counts (same number of raters per item)."""
    n = np.asarray(counts, float)
    m = n.sum(1)
    if len(n) == 0 or np.any(m != m[0]) or m[0] < 2:
        raise ValueError("Fleiss' kappa needs the same number (>= 2) of ratings for every item")
    m = m[0]
    p_j = n.sum(0) / n.sum()
    P_i = (np.sum(n * n, 1) - m) / (m * (m - 1))
    pe = np.sum(p_j ** 2)
    return float((P_i.mean() - pe) / (1 - pe)) if pe < 1 else float("nan")


def krippendorff_alpha(ratings, level="nominal"):
    """Krippendorff's alpha for a raters x items array with np.nan for missing ratings (Krippendorff 2004/2011).

    alpha = 1 - D_o / D_e, from the coincidence matrix o_ck = sum_u (pairs c-k in unit u) / (m_u - 1).
    level: nominal (any disagreement = 1), ordinal (rank distance via category frequencies), interval ((c-k)^2)."""
    R = np.asarray(ratings, float)
    vals = np.unique(R[~np.isnan(R)])
    if len(vals) < 2:
        return float("nan")
    ix = {v: k for k, v in enumerate(vals)}
    K = len(vals)
    o = np.zeros((K, K))
    for u in range(R.shape[1]):
        col = R[:, u][~np.isnan(R[:, u])]
        m = len(col)
        if m < 2:
            continue
        cnt = np.zeros(K)
        for v in col:
            cnt[ix[v]] += 1
        o += (np.outer(cnt, cnt) - np.diag(cnt)) / (m - 1)
    nc = o.sum(1)
    n = nc.sum()
    if n <= 1:
        return float("nan")
    c, k = np.indices((K, K))
    if level == "interval":
        d2 = (vals[c] - vals[k]) ** 2
    elif level == "ordinal":
        cum = np.concatenate([[0], np.cumsum(nc)])
        lo, hi = np.minimum(c, k), np.maximum(c, k)
        d2 = (cum[hi + 1] - cum[lo] - (nc[c] + nc[k]) / 2) ** 2
    else:
        d2 = (c != k).astype(float)
    do = np.sum(o * d2)
    de = np.sum(np.outer(nc, nc) * d2) / (n - 1)
    return float(1 - do / de) if de > 0 else float("nan")


def ratings_matrix(df, item="item_id", rater="rater", label="label"):
    """Long table (item, rater, label) -> (raters x items float array with nan, rater names, item ids, label map).
    Non-numeric labels are coded 0..K-1 in sorted order (fine for nominal; ordinal needs numeric or ordered codes)."""
    d = df[[item, rater, label]].dropna()
    labs = d[label]
    try:
        codes = labs.astype(float).to_numpy()
        mapping = None
    except (ValueError, TypeError):
        cats = sorted(labs.astype(str).unique(), key=_sort_key)
        mapping = {c: k for k, c in enumerate(cats)}
        codes = labs.astype(str).map(mapping).to_numpy(float)
    d = d.assign(_c=codes, **{rater: d[rater].astype(str), item: d[item].astype(str)})
    W = d.pivot_table(index=rater, columns=item, values="_c", aggfunc="first")
    return W.to_numpy(float), list(W.index), list(W.columns), mapping
