"""Statistics tools: accuracy with confidence intervals (and a coverage check), and paired comparison of two
models on the same items (McNemar, paired bootstrap, permutation)."""
from __future__ import annotations

import numpy as np

from .. import synth_stats as SS
from ..core_stats import ci, mcnemar, paired_bootstrap, permutation_paired, unpaired_diff_ci, wald, wilson, \
    clopper_pearson
from ..frames import as01, need, pick_models, unpack, wide_correct
from ..registry import Param, Tool, register
from ..results import Result

CORRECT_HELP = ("JSONL or CSV, one row per (item, model): `item_id`, `model`, `correct` (0/1, true/false, or a "
                "score in [0, 1]). Output of the scoring tools works directly.")
METHODS = ["wilson", "clopper-pearson", "bootstrap", "wald"]


def coverage(n, p, conf=0.95, reps=2000, n_boot=400, seed=0):
    """Share of simulated datasets (n items, true accuracy p) whose interval contains p, per method."""
    rng = np.random.default_rng(seed)
    k = rng.binomial(n, p, reps)
    out = {}
    for name, f in (("wilson", wilson), ("clopper-pearson", clopper_pearson), ("wald", wald)):
        lo, hi = f(k, np.full(reps, n), conf)
        out[name] = float(np.mean((lo <= p) & (p <= hi)))
    m = min(reps, 500)
    hits = 0
    for kk in k[:m]:
        x = np.r_[np.ones(kk), np.zeros(n - kk)]
        b = x[rng.integers(0, n, (n_boot, n))].mean(1)
        lo, hi = np.quantile(b, [(1 - conf) / 2, (1 + conf) / 2])
        hits += lo <= p <= hi
    out["bootstrap"] = hits / m
    return out


def _ci_run(data, method, conf, sim_n, sim_p):
    df, truth = unpack(data)
    df = need(df, ["item_id", "model", "correct"])
    df["_y"] = as01(df["correct"])
    rng = np.random.default_rng(0)
    res = Result(title="Accuracy with confidence intervals")
    rows, ser = [], []
    for k, (m, g) in enumerate(df.groupby("model", sort=False)):
        y = g["_y"].to_numpy()
        lo, hi = ci(y, method, conf, rng=rng)
        row = [m, len(y), round(y.mean(), 4), round(lo, 4), round(hi, 4), round(hi - lo, 4)]
        if "accuracy" in truth:
            t = truth["accuracy"][m]
            row += [t, "yes" if lo <= t <= hi else "no"]
        rows.append(row)
        ser.append({"name": m, "x": [k], "y": [y.mean()], "err": [(hi - lo) / 2], "kind": "scatter"})
        if "accuracy" in truth:
            ser.append({"name": f"{m} true", "x": [k + 0.15], "y": [truth["accuracy"][m]], "kind": "scatter",
                        "color": "#ffffff"})
    cols = ["model", "n", "accuracy", "low", "high", "width"] + (["true accuracy (sim)", "covers truth"]
                                                                 if "accuracy" in truth else [])
    res.metric("Models", len(rows), help="Number of models in the file.")
    res.metric("Mean CI width", float(np.mean([r[5] for r in rows])),
               help=f"Average width of the {conf:.0%} interval; halves only when n quadruples.")
    if "accuracy" in truth:
        res.metric("Intervals covering truth", f"{sum(r[-1] == 'yes' for r in rows)}/{len(rows)}",
                   help="How many models' intervals contain their true simulated accuracy.")
    res.table(f"Accuracy and {conf:.0%} {method} interval", cols, rows)
    res.plot("Accuracy with interval (white dot = truth in the demo)", ser, xlabel="model", ylabel="accuracy")
    cov = coverage(sim_n, sim_p, conf)
    res.table(f"Coverage check: {sim_n} items, true accuracy {sim_p} (2000 simulated eval sets)",
              ["method", "coverage", "target"], [[k, round(v, 3), conf] for k, v in cov.items()],
              caption="Coverage = share of simulated eval sets whose interval contains the true accuracy.")
    res.metric(f"Wald coverage (n={sim_n}, p={sim_p})", cov["wald"],
               help="The textbook p +- 1.96 SE interval under-covers for small n or accuracy near 0 or 1.")
    res.metric(f"Wilson coverage (n={sim_n}, p={sim_p})", cov["wilson"],
               help="Wilson stays close to the nominal level; Clopper-Pearson is conservative (above it).")
    res.note("Always report n and an interval with an accuracy. Two models whose intervals overlap may still differ "
             "significantly on the same items: use `paired_compare` for that question.")
    return res


register(Tool(
    id="accuracy_ci", title="Accuracy with confidence intervals", area="Statistics", level="routine",
    summary="Accuracy per model with Wilson, Clopper-Pearson, bootstrap or Wald intervals, plus a simulation of "
            "how often each interval really covers the truth.",
    help="""**What it does.** Gives each model's accuracy with a confidence interval and checks, by simulation,
whether each interval method achieves its nominal coverage for a chosen eval-set size.

**When to use it.** Every time you report an accuracy. An eval of 100 questions measures accuracy to about
+-0.09 at 95% confidence; that is often larger than the gap between the models being compared.

**How it works.** *Wilson*: inverts the score test, `(p + z^2/2n +- z sqrt(p(1-p)/n + z^2/4n^2)) / (1 + z^2/n)`;
good coverage even at small n or extreme p. *Clopper-Pearson*: exact beta quantiles; never under-covers but is
wide. *Bootstrap*: percentile interval from resampled items; also works for partial-credit scores. *Wald*:
`p +- z sqrt(p(1-p)/n)`; shown because it is common and fails (zero width at p = 0 or 1).

**Pitfalls.** All four assume independent items. If items share a passage or template use `clustered_se`;
if you ran several samples per item, average them per item first. Intervals for different models on the same
items are not independent: compare models with `paired_compare`.

**On the demo data.** Three simulated models (true accuracy 0.62, 0.71, 0.93) on 150 items. The coverage table
simulates 2000 eval sets of `sim_n` items.""",
    input_kind="jsonl", run=_ci_run, demo=SS.ci_demo, input_help=CORRECT_HELP,
    params=[
        Param("method", "Interval method", "choice", "wilson", "How the interval is computed (see help). Wilson is "
              "the recommended default for 0/1 scores; bootstrap for partial credit.", choices=METHODS),
        Param("conf", "Confidence level", "float", 0.95, "Probability the interval method covers the true accuracy "
              "over repeated eval sets.", 0.5, 0.999, 0.01),
        Param("sim_n", "Coverage check: items", "int", 30, "Eval-set size used in the coverage simulation.", 5, 5000,
              1),
        Param("sim_p", "Coverage check: true accuracy", "float", 0.9, "True accuracy used in the coverage "
              "simulation (values near 0 or 1 are where intervals differ most).", 0.01, 0.99, 0.01),
    ],
    references=["Wilson EB (1927) Probable inference, the law of succession, and statistical inference. J Am Stat "
                "Assoc 22:209-212.",
                "Brown LD, Cai TT, DasGupta A (2001) Interval estimation for a binomial proportion. Stat Sci "
                "16:101-133.",
                "Clopper CJ, Pearson ES (1934) The use of confidence or fiducial limits illustrated in the case of "
                "the binomial. Biometrika 26:404-413."],
    tags=["confidence interval", "Wilson", "bootstrap", "coverage", "error bars"],
))


# ---- paired comparison -----------------------------------------------------------------------------------------

def compare_paired(xa, xb, conf=0.95, n_boot=2000, n_perm=5000, seed=0):
    rng = np.random.default_rng(seed)
    mc = mcnemar(xa, xb)
    lo, hi = paired_bootstrap(xa, xb, conf, n_boot, rng)
    ulo, uhi = unpaired_diff_ci(xa, xb, conf)
    return {"diff": float(np.mean(xa) - np.mean(xb)), "lo": float(lo), "hi": float(hi), "ulo": float(ulo),
            "uhi": float(uhi), "p_perm": permutation_paired(xa, xb, n_perm, rng),
            "corr": float(np.corrcoef(xa, xb)[0, 1]) if np.std(xa) > 0 and np.std(xb) > 0 else float("nan"), **mc}


def _paired_run(data, model_a, model_b, conf, n_boot):
    df, truth = unpack(data)
    df = need(df, ["item_id", "model", "correct"])
    a, b = pick_models(df, model_a, model_b)
    W = wide_correct(df)[[a, b]].dropna()
    if len(W) < 2:
        raise ValueError("the two models share fewer than 2 items")
    xa, xb = W[a].to_numpy(), W[b].to_numpy()
    r = compare_paired(xa, xb, conf, n_boot)
    res = Result(title=f"{a} vs {b} on {len(W)} shared items")
    res.metric("Difference (A - B)", r["diff"], help="Accuracy of model A minus model B on the shared items.")
    res.metric(f"Paired {conf:.0%} CI", f"[{r['lo']:.3f}, {r['hi']:.3f}]",
               help="Bootstrap over items, keeping each item's pair of outcomes together.")
    res.metric("McNemar exact p", r["p_exact"], help="Binomial test on the discordant items only (one model right, "
               "the other wrong). Small p: the difference is unlikely under 'no difference'.")
    res.metric("Permutation p", r["p_perm"], help="Randomly swap the two models' outcomes within items; share of "
               "swaps with a difference at least as large as observed.")
    res.metric("Outcome correlation", r["corr"], help="Phi correlation of the two models' item outcomes. Higher "
               "correlation = more benefit from pairing.")
    if "accuracy" in truth:
        td = truth["accuracy"][a] - truth["accuracy"][b]
        res.metric("True difference (sim)", td, help="Population difference in the simulation.")
        res.metric("CI covers truth", "yes" if r["lo"] <= td <= r["hi"] else "no",
                   help="Whether the paired interval contains the true difference.")
    res.table("2 x 2 table of outcomes", ["", f"{b} right", f"{b} wrong"],
              [[f"{a} right", int(np.sum((xa > .5) & (xb > .5))), r["a_only"]],
               [f"{a} wrong", r["b_only"], int(np.sum((xa <= .5) & (xb <= .5)))]],
              caption="Only the off-diagonal (discordant) cells carry information about which model is better.")
    res.table("Paired vs unpaired analysis", ["analysis", "CI low", "CI high", "width"],
              [["paired bootstrap", round(r["lo"], 4), round(r["hi"], 4), round(r["hi"] - r["lo"], 4)],
               ["unpaired (ignores shared items)", round(r["ulo"], 4), round(r["uhi"], 4),
                round(r["uhi"] - r["ulo"], 4)]])
    res.plot("Difference with intervals", [
        {"name": "paired", "x": [0], "y": [r["diff"]], "err": [(r["hi"] - r["lo"]) / 2], "kind": "scatter"},
        {"name": "unpaired", "x": [1], "y": [r["diff"]], "err": [(r["uhi"] - r["ulo"]) / 2], "kind": "scatter"},
        {"name": "zero", "x": [-0.5, 1.5], "y": [0, 0], "kind": "line", "dash": True}],
        xlabel="0 = paired, 1 = unpaired", ylabel="accuracy difference (A - B)")
    res.note("Pairing removes the variation from item difficulty that both models share, so the paired interval "
             "is narrower when the models tend to get the same items right.")
    return res


register(Tool(
    id="paired_compare", title="Paired model comparison", area="Statistics", level="routine",
    summary="Is model A really better than model B on the same items? McNemar, paired bootstrap and permutation "
            "tests, with the paired vs unpaired interval side by side.",
    help="""**What it does.** Compares two models answered on the same items: difference in accuracy, a paired
confidence interval and two p-values, and shows how much narrower the paired interval is than an unpaired one.

**When to use it.** Any A/B claim: new prompt vs old, fine-tuned vs base, model X vs model Y on one eval set.

**How it works.** Only items where the models disagree are informative. *McNemar*: with b items only A got right
and c only B got right, under no difference b ~ Binomial(b + c, 1/2); exact two-sided p. *Paired bootstrap*:
resample items, keeping both outcomes of an item together, take the 2.5 and 97.5 percentiles of the mean
difference. *Permutation*: flip which model each item's outcome belongs to at random (sign-flip of the
per-item difference) and compare the observed difference with that null distribution.

**Pitfalls.** Testing many model pairs inflates false positives (correct for multiplicity). A significant
difference may be too small to matter: report the interval, not just p. Items sharing a passage need
clustered resampling (`clustered_se`).

**On the demo data.** Two simulated models (true accuracy 0.70 and 0.76) on 400 items with shared item
difficulty, so their outcomes are positively correlated.""",
    input_kind="jsonl", run=_paired_run, demo=SS.paired_demo, input_help=CORRECT_HELP,
    params=[
        Param("model_a", "Model A", "str", "", "Name of the first model as it appears in the `model` column. "
              "Empty = the first model in the file."),
        Param("model_b", "Model B", "str", "", "Name of the second model. Empty = the next model in the file."),
        Param("conf", "Confidence level", "float", 0.95, "Coverage of the interval for the difference.", 0.5,
              0.999, 0.01),
        Param("n_boot", "Bootstrap resamples", "int", 2000, "Resamples of items for the paired interval.", 200,
              20000, 100),
    ],
    references=["McNemar Q (1947) Note on the sampling error of the difference between correlated proportions or "
                "percentages. Psychometrika 12:153-157.",
                "Dietterich TG (1998) Approximate statistical tests for comparing supervised classification learning "
                "algorithms. Neural Comput 10:1895-1923.",
                "Miller E (2024) Adding error bars to evals: a statistical approach to language model evaluations. "
                "arXiv:2411.00640."],
    tags=["McNemar", "paired", "bootstrap", "permutation", "significance"],
))
