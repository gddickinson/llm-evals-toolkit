"""Statistics tools for eval design: power / sample size for a paired comparison, and clustered standard errors
for items that share a source passage."""
from __future__ import annotations

import numpy as np

from .. import synth_stats as SS
from ..core_stats import clustered_se, icc_oneway, naive_se, paired_mde, paired_n, paired_power, simulate_power, \
    unpaired_n, z_of
from ..frames import as01, need, unpack
from ..registry import Param, Tool, register
from ..results import Result


def _power_run(_data, n_items, acc_a, delta, rho, alpha, power):
    if acc_a + delta >= 1 or acc_a + delta <= 0:
        raise ValueError("acc_a + delta must lie between 0 and 1")
    need_n = paired_n(acc_a, delta, rho, alpha, power)
    need_u = unpaired_n(acc_a, delta, alpha, power)
    mde = paired_mde(n_items, acc_a, rho, alpha, power)
    pw = float(paired_power(n_items, acc_a, delta, rho, alpha))
    rng = np.random.default_rng(0)
    sim_at_need = simulate_power(need_n, acc_a, delta, rho, alpha, 2000, rng)
    res = Result(title="Power and sample size for a paired comparison")
    res.metric("Items needed", need_n, help=f"Items for {power:.0%} power to detect a difference of {delta} "
               "(paired test, normal approximation).")
    res.metric("Items needed if unpaired", need_u, help="What the same comparison would need if the two models "
               "were run on different items.")
    res.metric(f"Power with {n_items} items", pw, help="Chance of a significant result if the true difference is "
               "delta.")
    res.metric(f"Minimum detectable effect at {n_items}", mde, help=f"Smallest true difference detected with "
               f"{power:.0%} power by {n_items} items.")
    res.metric("Simulated power at items needed", sim_at_need,
               help="Monte-Carlo check: share of 2000 simulated eval sets of that size where the exact McNemar test "
                    "was significant. Should be close to the target power.")
    grid = np.unique(np.round(np.geomspace(20, max(4 * need_n, 2 * n_items, 100), 40)).astype(int))
    sim_grid = np.unique(np.round(np.geomspace(20, max(4 * need_n, 100), 8)).astype(int))
    sims = [simulate_power(n, acc_a, delta, rho, alpha, 1000, rng) for n in sim_grid]
    res.plot("Power against number of items", [
        {"name": "analytic (paired)", "x": grid, "y": paired_power(grid, acc_a, delta, rho, alpha), "kind": "line"},
        {"name": "simulated exact McNemar", "x": sim_grid, "y": sims, "kind": "scatter"},
        {"name": f"target {power}", "x": [grid[0], grid[-1]], "y": [power, power], "kind": "line", "dash": True}],
        xlabel="items in the eval set", ylabel="power", logx=True)
    ns = np.unique(np.round(np.geomspace(50, 20000, 30)).astype(int))
    res.plot("Minimum detectable effect against number of items", [
        {"name": f"rho = {r}", "x": ns, "y": [paired_mde(n, acc_a, r, alpha, power) for n in ns], "kind": "line"}
        for r in sorted({0.0, rho, min(0.8, rho + 0.3)})], xlabel="items", ylabel="detectable difference",
        logx=True, logy=True, caption="Higher correlation between the models' item outcomes = smaller detectable "
                                      "effect at the same n.")
    rows = [[d, paired_n(acc_a, d, rho, alpha, power), unpaired_n(acc_a, d, alpha, power)]
            for d in (0.01, 0.02, 0.03, 0.05, 0.1) if acc_a + d < 1]
    res.table("Items needed for other differences", ["difference", "paired", "unpaired"], rows)
    res.note(f"With {n_items} items you can reliably detect differences of about {mde:.3f}; smaller gaps reported "
             "between models on such a set are mostly noise.")
    return res


register(Tool(
    id="power_analysis", title="Power analysis and eval-set size", area="Statistics", level="advanced",
    summary="How many questions does an eval need to detect a given accuracy difference between two models? "
            "Analytic power, minimum detectable effect and a simulation check.",
    help="""**What it does.** Plans the size of an eval set for comparing two models on the same items: items
needed, power at a given size, the minimum detectable effect (MDE), and a Monte-Carlo check of the formula.

**When to use it.** Before building or buying an eval set, and before claiming that a 1-2 point gain is real.

**How it works.** Each item gives a paired difference d in {-1, 0, 1}. With model A accuracy p_a, B accuracy
p_a + delta and phi correlation rho between their outcomes, the cell probabilities are
`p11 = p_a p_b + rho sqrt(p_a(1-p_a)p_b(1-p_b))`, `p10 = p_a - p11`, `p01 = p_b - p11`, and
`Var(d) = p10 + p01 - (p10 - p01)^2`. Then `n = (z_{1-alpha/2} + z_{power})^2 Var(d) / delta^2` and the MDE solves
power(n, delta) = target. The unpaired figure uses `Var = p_a(1-p_a) + p_b(1-p_b)`. The simulation draws paired
outcomes from the four cell probabilities and applies the exact McNemar test.

**Pitfalls.** rho must be estimated from previous runs (`paired_compare` reports it); models of the same family
are usually strongly correlated (rho 0.3-0.6). The formula is a normal approximation; check small n with the
simulation. Clustered items need a design-effect correction (`clustered_se`).

**On the demo data.** No input: the defaults (accuracy 0.75, difference 0.03, rho 0.4) show that a 3-point gain
needs well over a thousand items.""",
    input_kind="none", run=_power_run, demo=lambda: None,
    params=[
        Param("n_items", "Items you have", "int", 500, "Size of your eval set, for the power and MDE at that size.",
              10, 1000000, 10),
        Param("acc_a", "Accuracy of model A", "float", 0.75, "Expected accuracy of the baseline model.", 0.01,
              0.99, 0.01),
        Param("delta", "Difference to detect", "float", 0.03, "True accuracy gain of model B over A that you want "
              "to be able to detect.", 0.001, 0.5, 0.005),
        Param("rho", "Outcome correlation", "float", 0.4, "Phi correlation between the two models' item outcomes "
              "(0 = independent; same-family models often 0.3-0.6).", -0.5, 0.95, 0.05),
        Param("alpha", "Significance level", "float", 0.05, "False-positive rate of the test (two-sided).", 0.001,
              0.2, 0.005),
        Param("power", "Target power", "float", 0.8, "Desired chance of detecting the difference if it is real.",
              0.5, 0.99, 0.01),
    ],
    references=["Miller E (2024) Adding error bars to evals: a statistical approach to language model evaluations. "
                "arXiv:2411.00640.",
                "Connor RJ (1987) Sample size for testing differences in proportions for the paired-sample design. "
                "Biometrics 43:207-211.",
                "Card D et al. (2020) With little power comes great responsibility. EMNLP 2020."],
    tags=["power", "sample size", "MDE", "McNemar", "planning"],
))


# ---- clustered standard errors ---------------------------------------------------------------------------------

def _clustered_run(data, cluster_col, conf):
    df, truth = unpack(data)
    df = need(df, ["item_id", "model", "correct"])
    if cluster_col not in df.columns:
        raise ValueError(f"no column {cluster_col!r} naming each item's cluster (passage, document, template)")
    z = z_of(conf)
    res = Result(title="Clustered standard errors")
    rows = []
    for m, g in df.groupby("model", sort=False):
        y, cl = as01(g["correct"]), g[cluster_col].astype(str).to_numpy()
        se_n, se_c = naive_se(y), clustered_se(y, cl)
        rows.append([m, len(y), len(set(cl)), round(y.mean(), 4), round(se_n, 4), round(se_c, 4),
                     round((se_c / se_n) ** 2, 3), round(icc_oneway(y, cl), 3),
                     f"[{y.mean() - z * se_c:.3f}, {y.mean() + z * se_c:.3f}]"])
    r0 = rows[0]
    res.metric("Naive SE", r0[4], help="sqrt(p(1-p)/n): assumes every item is independent.")
    res.metric("Clustered SE", r0[5], help="Cluster-robust SE: sums residuals within each cluster first.")
    res.metric("Design effect", r0[6], help="(clustered SE / naive SE)^2: how many times larger the variance really "
               "is. The effective number of items is n / design effect.")
    res.metric("Effective items", round(r0[1] / r0[6]), help="n divided by the design effect.")
    cols = ["model", "items", "clusters", "accuracy", "naive SE", "clustered SE", "design effect", "ICC",
            f"{conf:.0%} CI (clustered)"]
    if "clusters" in truth:
        t = truth
        Y = SS.simulate_cluster_means(t["accuracy"][r0[0]], t["clusters"], t["per"], t["cluster_sd"], t["item_sd"])
        true_se = float(Y.mean(1).std())
        res.metric("True SE (simulation)", true_se, help="Standard deviation of the accuracy over 2000 fresh eval "
                   "sets drawn from the same clustered generator.")
        g = np.repeat(np.arange(t["clusters"]), t["per"])
        p = Y.mean(1)
        se_naive = np.sqrt(p * (1 - p) / Y.shape[1])
        s = np.stack([np.bincount(g, weights=row - row.mean()) for row in Y[:1000]])
        se_cl = np.sqrt(t["clusters"] / (t["clusters"] - 1) * (s ** 2).sum(1)) / Y.shape[1]
        acc = t["accuracy"][r0[0]]
        cov_n = float(np.mean(np.abs(p[:1000] - acc) <= z * se_naive[:1000]))
        cov_c = float(np.mean(np.abs(p[:1000] - acc) <= z * se_cl))
        res.table("Coverage of the true accuracy over 1000 simulated eval sets", ["interval", "coverage", "target"],
                  [["naive", round(cov_n, 3), conf], ["clustered", round(cov_c, 3), conf]])
        res.metric("Naive CI coverage (sim)", cov_n, help="How often the naive interval contains the truth.")
        res.metric("Clustered CI coverage (sim)", cov_c, help="How often the clustered interval contains the truth.")
    res.table("Per model", cols, rows)
    g0 = df[df["model"] == r0[0]]
    cm = g0.assign(_y=as01(g0["correct"])).groupby(cluster_col)["_y"].agg(["mean", "size"])
    h, e = np.histogram(cm["mean"], bins=np.linspace(0, 1, 11))
    res.plot("Accuracy per cluster", [{"name": "clusters", "x": (e[:-1] + e[1:]) / 2, "y": h, "kind": "bar"}],
             xlabel="cluster accuracy", ylabel="clusters", caption="A wide spread (many all-right or all-wrong "
             "passages) means items within a passage are correlated.")
    res.note("Items about the same passage succeed or fail together, so 300 questions on 60 passages carry less "
             "information than 300 independent questions. Report the clustered interval.")
    return res


register(Tool(
    id="clustered_se", title="Clustered standard errors", area="Statistics", level="advanced",
    summary="Correct the error bar on accuracy when several items share a source passage, document or template "
            "(cluster-robust SE, design effect, ICC).",
    help="""**What it does.** Computes the standard error of accuracy allowing for correlation within clusters of
items, and shows how much the naive error bar understates the uncertainty.

**When to use it.** Reading-comprehension sets (several questions per paper abstract), templated items (one
template, many filled-in numbers), multi-turn tasks, or several samples per question.

**How it works.** With residuals `r_i = x_i - mean(x)` and cluster sums `S_g = sum_{i in g} r_i`, the
cluster-robust variance of the mean is `G/(G-1) * sum_g S_g^2 / n^2` (Liang-Zeger sandwich estimator with the
usual small-sample factor). Design effect = (clustered SE / naive SE)^2; for equal clusters of size m it is
about `1 + (m - 1) ICC`. ICC is the one-way ANOVA intra-cluster correlation.

**Pitfalls.** Needs enough clusters (roughly 30 or more) to be reliable; with few clusters it is itself noisy.
Define clusters by what could make items fail together, decided before seeing results.

**On the demo data.** One simulated model, 60 passages x 5 questions, with a passage effect (SD 1.2 on the logit
scale) and an item effect (SD 0.8). The true SE comes from 2000 fresh simulated eval sets.""",
    input_kind="jsonl", run=_clustered_run, demo=SS.clustered_demo,
    input_help="JSONL or CSV: `item_id`, `model`, `correct` and a cluster column (default `cluster`; e.g. the "
               "passage or document id).",
    params=[
        Param("cluster_col", "Cluster column", "str", "cluster", "Column that names the passage/document/template "
              "each item comes from."),
        Param("conf", "Confidence level", "float", 0.95, "Coverage of the reported intervals.", 0.5, 0.999, 0.01),
    ],
    references=["Miller E (2024) Adding error bars to evals: a statistical approach to language model evaluations. "
                "arXiv:2411.00640.",
                "Liang K-Y, Zeger SL (1986) Longitudinal data analysis using generalized linear models. Biometrika "
                "73:13-22.",
                "Kish L (1965) Survey Sampling. Wiley."],
    tags=["clustered", "design effect", "ICC", "standard error"],
))
