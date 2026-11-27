"""Judge validation tools: Cohen's kappa and confusion matrix (LLM judge vs a human), and multi-rater agreement
(Fleiss' kappa, Krippendorff's alpha, leave-one-rater-out) to see whether a judge can stand in for a human."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .. import synth_judges as SJ
from ..core_agree import cohen_kappa, confusion, fleiss_kappa, kappa_from_table, krippendorff_alpha, ratings_matrix
from ..frames import unpack
from ..registry import Param, Tool, register
from ..results import Result


def _kappa_run(data, col_a, col_b, order, weights, n_boot):
    df, truth = unpack(data)
    for c in (col_a, col_b):
        if c not in df.columns:
            raise ValueError(f"no column {c!r}; columns are {list(df.columns)}")
    d = df[[col_a, col_b]].dropna().astype(str)
    if len(d) == 0:
        raise ValueError("no rows with both labels")
    labels = [x.strip() for x in order.split(",") if x.strip()] or None
    if labels:
        extra = (set(d[col_a]) | set(d[col_b])) - set(labels)
        if extra:
            raise ValueError(f"labels {sorted(extra)} are missing from the category order")
    C, labs = confusion(d[col_a], d[col_b], labels)
    k = kappa_from_table(C, weights)
    rng = np.random.default_rng(0)
    a, b = d[col_a].to_numpy(), d[col_b].to_numpy()
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        boots.append(cohen_kappa(a[idx], b[idx], weights, labs))
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    res = Result(title=f"Agreement: {col_a} vs {col_b}")
    res.metric(f"Cohen's kappa ({weights})", k, help="Agreement corrected for chance: 1 = perfect, 0 = what two "
               "raters guessing with these label frequencies would reach.")
    res.metric("95% CI", f"[{lo:.3f}, {hi:.3f}]", help="Bootstrap over items.")
    res.metric("Raw agreement", float(np.trace(C) / C.sum()), help="Share of items with the same label (not "
               "chance-corrected; high whenever one label dominates).")
    if "kappa" in truth:
        tk = truth["kappa"] if weights == "none" else (truth["kappa_quadratic"] if weights == "quadratic" else
                                                        kappa_from_table(truth["joint"], weights))
        res.metric("True kappa (sim)", tk, help="Population kappa from the judge's known confusion matrix.")
    res.table("Confusion matrix (rows: " + col_a + ", columns: " + col_b + ")", [col_a + " \\ " + col_b] + labs,
              [[lab] + list(map(int, r)) for lab, r in zip(labs, C)])
    rows = []
    for i, lab in enumerate(labs):
        tp = C[i, i]
        prec = tp / C[:, i].sum() if C[:, i].sum() else float("nan")
        rec = tp / C[i].sum() if C[i].sum() else float("nan")
        rows.append([lab, int(C[i].sum()), int(C[:, i].sum()), round(prec, 3), round(rec, 3)])
    res.table(f"Per label ({col_b} judged against {col_a})", ["label", f"n {col_a}", f"n {col_b}",
                                                             "precision", "recall"], rows)
    res.image("Confusion matrix (row-normalised)", C / np.maximum(C.sum(1, keepdims=True), 1),
              "Rows: " + col_a + " labels, columns: " + col_b + " labels, in the order of the table. Bright "
              "diagonal = agreement.", cmap="magma", vmin=0, vmax=1)
    res.note("Read the off-diagonal cells: a judge that turns 'partial' into 'correct' inflates every accuracy it "
             "reports. Kappa above about 0.8 is usually needed before replacing a human grader.")
    return res


register(Tool(
    id="kappa", title="Judge vs human: Cohen's kappa and confusion matrix", area="Judges & agreement",
    level="routine",
    summary="How well does an LLM judge agree with a human grader? Chance-corrected agreement (unweighted or "
            "weighted kappa) with a bootstrap interval, a confusion matrix and per-label precision/recall.",
    help="""**What it does.** Compares two sets of labels on the same items (typically a human grader and an LLM
judge) and reports kappa, its interval, the confusion matrix and where the judge errs.

**When to use it.** Before trusting an LLM judge, on a sample of items that humans have also graded (100-300 is
typical).

**How it works.** With observed agreement p_o and chance agreement p_e (from each rater's label frequencies),
`kappa = (p_o - p_e) / (1 - p_e)`. Weighted kappa uses disagreement weights for ordered labels: linear |i-j| or
quadratic (i-j)^2 / (k-1)^2, so 'correct' vs 'partial' costs less than 'correct' vs 'incorrect'. The category
order sets which labels are neighbours. Interval: bootstrap over items.

**Pitfalls.** Kappa depends on label prevalence: the same judge gets a lower kappa on a set where one label is
rare. Always look at the confusion matrix: systematic leniency matters more than the single number. Agreement
with one human is limited by that human's own reliability (see `multi_rater`).

**On the demo data.** 300 answers labelled incorrect / partial / correct by a human; a simulated lenient judge
turns 35% of 'partial' into 'correct'. The true population kappa follows from its confusion matrix.""",
    input_kind="table", run=_kappa_run, demo=SJ.kappa_demo,
    input_help="CSV (or JSONL) with one row per item and one column per rater, e.g. `item_id,human,judge`.",
    params=[
        Param("col_a", "Reference rater column", "str", "human", "Column with the reference labels (usually the "
              "human grader)."),
        Param("col_b", "Judge column", "str", "judge", "Column with the labels to check (usually the LLM judge)."),
        Param("order", "Category order", "str", "incorrect,partial,correct", "Comma-separated labels from lowest to "
              "highest. Needed for weighted kappa; empty = sorted labels."),
        Param("weights", "Weights", "choice", "none", "none: every disagreement counts the same; linear/quadratic: "
              "near-misses on an ordered scale count less.", choices=["none", "linear", "quadratic"]),
        Param("n_boot", "Bootstrap resamples", "int", 1000, "Resamples of items for the kappa interval.", 100, 10000,
              100),
    ],
    references=["Cohen J (1960) A coefficient of agreement for nominal scales. Educ Psychol Meas 20:37-46.",
                "Cohen J (1968) Weighted kappa. Psychol Bull 70:213-220.",
                "Zheng L et al. (2023) Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS 2023 "
                "Datasets and Benchmarks."],
    tags=["kappa", "LLM judge", "confusion matrix", "inter-rater"],
))


# ---- several raters ------------------------------------------------------------------------------------------

def _multi_run(data, level, judge):
    df, truth = unpack(data)
    need_cols = {"item_id", "rater", "label"}
    if not need_cols <= set(df.columns):
        raise ValueError(f"need columns {sorted(need_cols)}; found {list(df.columns)}")
    R, raters, items, mapping = ratings_matrix(df)
    if len(raters) < 2:
        raise ValueError("need at least two raters")
    if mapping is not None and level != "nominal":
        raise ValueError("labels are not numbers: use level=nominal, or code ordered labels as 1, 2, 3 ...")
    alpha = krippendorff_alpha(R, level)
    res = Result(title="Agreement among raters")
    res.metric(f"Krippendorff's alpha ({level})", alpha, help="1 = perfect agreement, 0 = chance level; handles "
               "missing ratings and any number of raters.")
    hum = [k for k, r in enumerate(raters) if r != judge]
    if judge in raters:
        a_h = krippendorff_alpha(R[hum], level)
        res.metric("Alpha, humans only", a_h, help="Agreement among the other raters without the judge.")
        res.metric("Alpha, with judge", alpha, help="If adding the judge does not lower alpha, it agrees with the "
                   "humans about as well as they agree with each other.")
    rows = []
    for k, r in enumerate(raters):
        others = [x for x in range(len(raters)) if x != k]
        loo = krippendorff_alpha(R[others], level)
        om = np.nanmean(R[others], 0)
        ok = ~np.isnan(R[k]) & ~np.isnan(om)
        rho = spearmanr(R[k][ok], om[ok]).statistic if ok.sum() > 2 else float("nan")
        offset = float(np.mean(R[k][ok] - om[ok])) if mapping is None else float("nan")
        row = [r, int((~np.isnan(R[k])).sum()), round(loo, 4), round(loo - alpha, 4), round(rho, 4),
               round(offset, 3)]
        if "raters" in truth and r in truth["raters"]:
            row += list(truth["raters"][r])
        rows.append(row)
    cols = ["rater", "ratings", "alpha without this rater", "change", "Spearman with others' mean",
            "mean offset vs others"] + (["true noise SD (sim)", "true bias (sim)"] if len(rows[0]) > 6 else [])
    res.table("Leave-one-rater-out", cols, rows, caption="A rater whose removal raises alpha (positive change) "
              "agrees less than the rest; a non-zero offset is a systematic bias (rates higher or lower).")
    if len(rows[0]) > 6:
        res.metric("Rank corr: agreement vs true noise", spearmanr([r[4] for r in rows],
                                                                   [r[6] for r in rows]).statistic,
                   help="Should be strongly negative: noisier raters agree less with the others.")
        jr = [r for r in rows if r[0] == judge]
        if jr:
            res.metric("Judge offset (est. / true)", f"{jr[0][5]:+.2f} / {jr[0][7]:+.2f}",
                       help="Estimated mean offset of the judge vs the other raters' mean, and the simulated bias "
                            "(rounding to the 1-5 scale and clipping shrink it a little).")
    complete = ~np.isnan(R).any(0)
    if complete.sum() >= 2:
        cats = np.unique(R[:, complete])
        counts = np.stack([(R[:, complete] == c).sum(0) for c in cats], 1)
        res.metric("Fleiss' kappa (complete items)", fleiss_kappa(counts),
                   help=f"Nominal agreement on the {int(complete.sum())} items rated by every rater.")
    pair = np.full((len(raters), len(raters)), np.nan)
    for i in range(len(raters)):
        for j in range(len(raters)):
            pair[i, j] = 1.0 if i == j else krippendorff_alpha(R[[i, j]], level)
    res.table("Pairwise alpha", ["rater"] + raters, [[r] + [round(v, 3) for v in pair[i]]
                                                    for i, r in enumerate(raters)])
    res.image("Pairwise alpha", np.nan_to_num(pair, nan=0), "Rows and columns: raters in table order.",
              cmap="viridis", vmin=0, vmax=1)
    vals = pd.Series(R[~np.isnan(R)]).value_counts().sort_index()
    res.plot("Label distribution", [{"name": "ratings", "x": vals.index.to_numpy(), "y": vals.values,
                                     "kind": "bar"}], xlabel="label (code)", ylabel="ratings")
    return res


register(Tool(
    id="multi_rater", title="Multi-rater agreement (Krippendorff's alpha, Fleiss' kappa)", area="Judges & agreement",
    level="advanced",
    summary="Agreement among several human raters and an LLM judge, with missing ratings allowed; leave-one-rater-"
            "out analysis shows whether the judge agrees with humans as well as they agree with each other.",
    help="""**What it does.** Measures agreement among any number of raters (humans and judges), finds the rater who
agrees least, estimates each rater's systematic offset, and compares alpha with and without the LLM judge.

**When to use it.** Validating an LLM judge against a panel of annotators; auditing an annotation project;
deciding whether ratings are reliable enough to use as ground truth.

**How it works.** *Krippendorff's alpha* = 1 - D_o / D_e, where D_o is the observed disagreement among ratings of
the same item and D_e the disagreement expected from all ratings pooled. Disagreement between values c and k is
1 if different (nominal), (c - k)^2 (interval), or based on how many ratings fall between them (ordinal). Items
with one rating are skipped; missing ratings are allowed. *Fleiss' kappa* generalises Cohen's kappa to m raters
(complete items only, nominal). Leave-one-out: alpha recomputed without each rater.

**Pitfalls.** Alpha below about 0.67 is usually too low to draw conclusions from (Krippendorff's rule of
thumb). A judge can match humans in agreement yet be biased (always half a point higher): check the offset
column. Ordinal and interval levels need numeric labels.

**On the demo data.** 120 answers rated 1-5 by four humans (noise SD 0.5-1.3; human-4 is sloppy) and a judge
(noise SD 0.55, +0.6 bias), 10% of ratings missing.""",
    input_kind="jsonl", run=_multi_run, demo=SJ.raters_demo,
    input_help="JSONL or CSV in long format: `item_id`, `rater`, `label` (one row per rating; missing ratings "
               "simply have no row).",
    params=[
        Param("level", "Measurement level", "choice", "interval", "nominal: unordered categories; ordinal: ordered "
              "labels; interval: numeric scale where distances matter (e.g. 1-5 scores).",
              choices=["nominal", "ordinal", "interval"]),
        Param("judge", "Judge rater name", "str", "llm-judge", "Name (in the `rater` column) of the LLM judge, for "
              "the with/without comparison. Empty = none."),
    ],
    references=["Krippendorff K (2004) Content Analysis: An Introduction to Its Methodology, 2nd ed. Sage.",
                "Hayes AF, Krippendorff K (2007) Answering the call for a standard reliability measure for coding "
                "data. Commun Methods Meas 1:77-89.",
                "Fleiss JL (1971) Measuring nominal scale agreement among many raters. Psychol Bull 76:378-382."],
    tags=["Krippendorff", "Fleiss", "annotation", "LLM judge", "reliability"],
))
