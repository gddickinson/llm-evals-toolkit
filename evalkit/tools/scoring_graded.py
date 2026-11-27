"""Scoring tools that give graded or sampled credit: rubric / checklist scores, string similarity (token F1,
ROUGE-L) and the unbiased pass@k estimator."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .. import synth_scoring as S
from ..core_stats import bootstrap_mean_ci
from ..core_text import rouge_l, token_f1
from ..frames import as01, need, unpack
from ..registry import Param, Tool, register
from ..results import Result


# ---- rubric / checklist -----------------------------------------------------------------------------------------

def rubric_scores(df, critical=()):
    """Weighted share of criteria met per (item, model): sum(w * met) / sum(w). Failing any `critical` criterion
    sets that item's score to 0. Returns a DataFrame item_id, model, score."""
    d = df.assign(_m=as01(df["met"]), _w=df["weight"].astype(float) if "weight" in df else 1.0)
    d["_wm"] = d["_w"] * d["_m"]
    g = d.groupby(["model", "item_id"], sort=False)
    out = (g["_wm"].sum() / g["_w"].sum()).rename("score").reset_index()
    if critical:
        crit = d[d["criterion"].astype(str).isin(critical)]
        failed = crit[crit["_m"] < 0.5].set_index(["model", "item_id"]).index
        out.loc[out.set_index(["model", "item_id"]).index.isin(failed), "score"] = 0.0
    return out


def _rubric_run(data, critical, n_boot):
    df, truth = unpack(data)
    df = need(df, ["item_id", "model", "criterion", "met"])
    crit = [c.strip() for c in critical.split(",") if c.strip()]
    unknown = set(crit) - set(df["criterion"].astype(str))
    if unknown:
        raise ValueError(f"critical criteria not in the data: {sorted(unknown)}")
    sc = rubric_scores(df, crit)
    res = Result(title="Rubric scores")
    rng = np.random.default_rng(0)
    rows, ser = [], []
    for k, (m, g) in enumerate(sc.groupby("model", sort=False)):
        lo, hi = bootstrap_mean_ci(g["score"].to_numpy(), n_boot=n_boot, rng=rng)
        row = [m, len(g), round(g["score"].mean(), 4), round(lo, 4), round(hi, 4)]
        if "score" in truth and not crit:
            row.append(round(truth["score"][m], 4))
        rows.append(row)
        ser.append({"name": m, "x": [k], "y": [g["score"].mean()], "err": [(hi - lo) / 2], "kind": "scatter"})
    cols = ["model", "items", "mean score", "CI low", "CI high"] + (["true score (sim)"] if len(rows[0]) > 5 else [])
    res.metric("Models", len(rows), help="Number of models scored.")
    res.metric("Items", sc["item_id"].nunique(), help="Number of distinct items.")
    if len(rows[0]) > 5:
        err = max(abs(r[2] - r[5]) for r in rows)
        res.metric("Max error vs truth", err, help="Largest |estimated - true| mean score over models (simulation).")
        res.metric("Truth inside CI", f"{sum(r[3] <= r[5] <= r[4] for r in rows)}/{len(rows)}",
                   help="Models whose true score lies inside the 95% bootstrap interval.")
    res.table("Mean rubric score per model (95% bootstrap CI over items)", cols, rows)
    res.plot("Mean score with 95% CI", ser, xlabel="model", ylabel="weighted rubric score")
    d = df.assign(_m=as01(df["met"]))
    piv = d.pivot_table(index="criterion", columns="model", values="_m", aggfunc="mean")
    res.table("Pass rate per criterion", ["criterion"] + list(piv.columns),
              [[c] + [round(v, 3) for v in r] for c, r in zip(piv.index, piv.to_numpy())])
    res.image("Criterion x model pass rates", piv.to_numpy(), "Rows: criteria (table order); columns: models; "
              "bright = met more often.", cmap="viridis", vmin=0, vmax=1)
    res.note("The per-criterion table says *why* a model scores lower; the weighted mean alone hides it. Mark "
             "safety or correctness criteria as critical if failing them should zero the item.")
    return res


register(Tool(
    id="rubric_score", title="Rubric and checklist scoring", area="Scoring", level="routine",
    summary="Combine per-criterion judgements (met / not met, with weights) into item and model scores with "
            "bootstrap intervals and a per-criterion breakdown.",
    help="""**What it does.** Turns checklist judgements (from human graders or an LLM judge) into a weighted score
per item, a mean per model with a bootstrap interval, and a pass-rate table per criterion.

**When to use it.** Open-ended scientific answers (a derivation, an experimental design, an explanation) graded
against a rubric such as "states the correct value", "shows the formula", "uses correct units".

**How it works.** Item score = sum(weight x met) / sum(weight); `met` can be 0/1 or partial credit in [0, 1].
Criteria listed as *critical* zero the item when failed. Model intervals resample items (percentile bootstrap).

**Pitfalls.** Weights change rankings: decide them before looking at results. Per-criterion judgements by an LLM
judge must themselves be validated (`kappa`, `multi_rater`). Criteria that nearly every answer meets add no
information.

**On the demo data.** Three simulated models, 60 items, five criteria with known pass probabilities, so the true
weighted score of each model is known exactly.""",
    input_kind="jsonl", run=_rubric_run, demo=S.rubric_demo,
    input_help="JSONL or CSV, one row per (item, model, criterion): `item_id`, `model`, `criterion`, `met` (0/1, "
               "true/false or a fraction), optional `weight` (default 1).",
    params=[
        Param("critical", "Critical criteria", "str", "", "Comma-separated criterion names; failing any of them "
              "sets the item score to 0. Empty = none."),
        Param("n_boot", "Bootstrap resamples", "int", 2000, "Resamples of items for the confidence interval. More "
              "= steadier interval, slower.", 200, 20000, 100),
    ],
    references=["Efron B, Tibshirani RJ (1993) An Introduction to the Bootstrap. Chapman & Hall.",
                "Arora RK et al. (2025) HealthBench: evaluating large language models towards improved human health. "
                "arXiv preprint."],
    tags=["rubric", "checklist", "grading", "bootstrap"],
))


# ---- string similarity ------------------------------------------------------------------------------------------

def _sim_run(data, metric):
    df, truth = unpack(data)
    df = need(df, ["item_id", "model", "response", "reference"])
    df["token_f1"] = [token_f1(r, g) for r, g in zip(df["response"], df["reference"])]
    df["rouge_l"] = [rouge_l(r, g) for r, g in zip(df["response"], df["reference"])]
    res = Result(title="String similarity to the reference")
    res.metric(f"Mean {metric}", df[metric].mean(), help="Average over all responses (0 = no overlap, 1 = same).")
    rows = [[m, len(g), round(g["token_f1"].mean(), 4), round(g["rouge_l"].mean(), 4)]
            for m, g in df.groupby("model", sort=False)]
    cols = ["model", "n", "token F1", "ROUGE-L"]
    if "quality" in truth:
        q = truth["quality"]
        for name in ("token_f1", "rouge_l"):
            res.metric(f"Spearman {name} vs truth", spearmanr(df[name], q).statistic,
                       help="Rank correlation between the metric and the known true answer quality.")
        for r in rows:
            r.append(round(float(q[(df["model"] == r[0]).to_numpy()].mean()), 4))
        cols.append("true quality (sim)")
        res.plot("Metric vs true quality", [
            {"name": "token F1", "x": q, "y": df["token_f1"], "kind": "scatter"},
            {"name": "ROUGE-L", "x": q, "y": df["rouge_l"], "kind": "scatter"},
            {"name": "y = x", "x": [0, 1], "y": [0, 1], "kind": "line", "dash": True}],
            xlabel="true quality (share of reference words kept)", ylabel="score",
            caption="Reordered answers keep their token F1 but lose ROUGE-L (the order-aware longest common "
                    "subsequence), which shows as the lower ROUGE-L cloud.")
    res.table("Per model", cols, rows)
    res.table("Scores per response (first 60)", ["item_id", "model", "token_f1", "rouge_l", "response"],
              df[["item_id", "model", "token_f1", "rouge_l", "response"]].round(4).head(60).to_numpy().tolist())
    res.note("Overlap metrics reward copying the reference's words. A correct paraphrase can score low; a fluent "
             "wrong answer that reuses the question's words can score high. Use them for short answers or as a "
             "screen, and validate against human grades.")
    return res


register(Tool(
    id="text_similarity", title="String similarity: token F1 and ROUGE-L", area="Scoring", level="routine",
    summary="Score short free-text answers by word overlap with a reference (token F1) and longest common "
            "subsequence (ROUGE-L).",
    help="""**What it does.** Gives every response two partial-credit scores between 0 and 1 against its reference,
and averages them per model.

**When to use it.** One-sentence answers or explanations where exact match is too harsh but a full rubric is too
costly; or as a cheap screen before human or judge grading.

**How it works.** Both texts are normalised (lower case, no punctuation or articles) and split into words.
*Token F1*: precision = shared words / response words, recall = shared words / reference words (counting
repeats), F1 = 2PR / (P + R). *ROUGE-L*: the same formula with the length of the longest common subsequence
(words in the same order, gaps allowed) in place of the shared-word count.

**Pitfalls.** Synonyms and paraphrases get no credit; negation ("is not") barely changes the score. Long
responses lose precision. Never compare these numbers across datasets with different reference lengths.

**On the demo data.** 144 responses whose true quality is the share of reference words kept (the rest replaced
by unrelated science words); a quarter are also reordered. Spearman correlations with the truth are reported.""",
    input_kind="jsonl", run=_sim_run, demo=S.similarity_demo,
    input_help="JSONL or CSV: `item_id`, `model`, `response`, `reference` (the reference answer text).",
    params=[Param("metric", "Headline metric", "choice", "token_f1", "Which score is shown as the headline "
                  "number (both are always computed).", choices=["token_f1", "rouge_l"])],
    references=["Lin C-Y (2004) ROUGE: a package for automatic evaluation of summaries. Text Summarization "
                "Branches Out, ACL Workshop:74-81.",
                "Rajpurkar P et al. (2016) SQuAD: 100,000+ questions for machine comprehension of text. EMNLP."],
    tags=["F1", "ROUGE", "similarity", "free text"],
))


# ---- pass@k -------------------------------------------------------------------------------------------------------

def pass_at_k(n, c, k):
    """Unbiased pass@k = 1 - C(n-c, k) / C(n, k) per problem (Chen et al. 2021), computed as a stable product.
    Requires k <= n."""
    n, c = np.asarray(n, int), np.asarray(c, int)
    if np.any(k > n):
        raise ValueError(f"k = {k} is larger than the number of samples n for some problems")
    out = np.ones(len(n))
    for i, (ni, ci) in enumerate(zip(n, c)):
        if ni - ci >= k:
            out[i] = 1 - np.prod(1 - k / np.arange(ni - ci + 1, ni + 1))
    return out


def _counts(df):
    if {"n", "c"} <= set(df.columns):
        return df[["item_id", "model", "n", "c"]].astype({"n": int, "c": int})
    d = need(df, ["item_id", "model", "correct"])
    d = d.assign(_y=as01(d["correct"]))
    g = d.groupby(["model", "item_id"], sort=False)["_y"]
    return g.agg(n="size", c="sum").reset_index().astype({"c": int})


def _passk_run(data, ks):
    df, truth = unpack(data)
    cnt = _counts(df)
    try:
        klist = sorted({int(x) for x in str(ks).split(",") if x.strip()})
    except ValueError:
        raise ValueError("k values must be comma-separated integers, e.g. 1,5,10") from None
    if not klist or min(klist) < 1:
        raise ValueError("give at least one k >= 1")
    nmin = int(cnt["n"].min())
    res = Result(title="pass@k")
    rows, series = [], []
    grid = list(range(1, nmin + 1))
    for m, g in cnt.groupby("model", sort=False):
        n, c = g["n"].to_numpy(), g["c"].to_numpy()
        row = [m, len(g)]
        for k in klist:
            if k > nmin:
                row += [None, None]
                continue
            row += [round(pass_at_k(n, c, k).mean(), 4), round(float(np.mean(1 - (1 - c / n) ** k)), 4)]
        if "p" in truth:
            p = truth["p"][m]
            row += [round(float(np.mean(1 - (1 - p) ** k)), 4) for k in klist]
            series.append({"name": f"{m} true", "x": grid, "y": [np.mean(1 - (1 - p) ** k) for k in grid],
                           "kind": "line", "dash": True})
        series.append({"name": f"{m} unbiased", "x": grid, "y": [pass_at_k(n, c, k).mean() for k in grid],
                       "kind": "line"})
        series.append({"name": f"{m} naive", "x": grid, "y": [np.mean(1 - (1 - c / n) ** k) for k in grid],
                       "kind": "scatter"})
        rows.append(row)
    cols = ["model", "problems"] + [f"{s} k={k}" for k in klist for s in ("pass@", "naive")]
    if "p" in truth:
        cols += [f"true k={k}" for k in klist]
        est = [r[2 + 2 * j] for r in rows for j in range(len(klist)) if r[2 + 2 * j] is not None]
        tru = [r[2 + 2 * len(klist) + j] for r in rows for j in range(len(klist)) if r[2 + 2 * j] is not None]
        nai = [r[3 + 2 * j] for r in rows for j in range(len(klist)) if r[3 + 2 * j] is not None]
        big = [klist[j] > 1 for r in rows for j in range(len(klist)) if r[3 + 2 * j] is not None]
        res.metric("Max |unbiased - true|", max(abs(a - b) for a, b in zip(est, tru)),
                   help="Largest error of the unbiased estimator over models and k (simulation truth).")
        if any(big):
            gap = (np.array(nai) - np.array(tru))[np.array(big)]
            res.metric("Mean naive bias (k > 1)", float(gap.mean()),
                       help="Average (naive - true) over k > 1: the plug-in 1-(1-c/n)^k is biased low.")
    res.metric("Samples per problem (min)", nmin, help="pass@k is only defined for k <= n.")
    res.table("pass@k per model", cols, rows)
    res.plot("pass@k against k", series, xlabel="k (attempts allowed)", ylabel="pass@k",
             caption="Lines: unbiased estimator; dots: naive plug-in; dashed: truth (demo).")
    return res


register(Tool(
    id="pass_at_k", title="pass@k (unbiased estimator)", area="Scoring", level="routine",
    summary="Estimate the chance that at least one of k sampled answers is correct, from n >= k samples per "
            "problem, without the bias of the plug-in formula.",
    help="""**What it does.** Reports pass@k per model for chosen k from n sampled attempts per problem, next to the
naive estimate.

**When to use it.** Code generation, derivations or any task with an automatic checker where you sample several
answers per problem (temperature > 0) and care whether *any* of k attempts succeeds.

**How it works.** With n samples of which c pass, the unbiased estimate is
`pass@k = 1 - C(n-c, k) / C(n, k)`, averaged over problems (Chen et al. 2021): it is the chance that a random
subset of k of the n samples contains a pass. Computed as `1 - prod_{i=n-c+1..n}(1 - k/i)` to avoid huge
binomials. The naive `1 - (1 - c/n)^k` plugs the sample rate into the formula and is biased low (Jensen).

**Pitfalls.** Use n well above k (n >= 2k; Chen et al. used n = 200 for k <= 100). Problems are not exchangeable:
report a CI over problems. pass@k rewards diversity as well as accuracy.

**On the demo data.** Two simulated models, 80 problems with per-problem solve rates drawn from Beta
distributions, n = 20 samples each, so the true pass@k is known.""",
    input_kind="jsonl", run=_passk_run, demo=S.passk_demo,
    input_help="JSONL or CSV, either one row per problem with counts (`item_id`, `model`, `n` samples, `c` correct) "
               "or one row per sample (`item_id`, `model`, `correct`).",
    params=[Param("ks", "k values", "str", "1,5,10", "Comma-separated numbers of attempts, each <= the samples "
                  "per problem.")],
    references=["Chen M et al. (2021) Evaluating large language models trained on code. arXiv:2107.03374.",
                "Kulal S et al. (2019) SPoC: search-based pseudocode to code. NeurIPS 2019."],
    tags=["pass@k", "sampling", "code", "unbiased estimator"],
))
