"""Ranking tools: Elo and Bradley-Terry from pairwise preferences (bootstrap intervals), and two-parameter IRT for
item difficulty / discrimination and model ability, which also flags too-easy and broken items."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr

from .. import synth_judges as SJ
from .. import synth_stats as SS
from ..core_rank import ELO_SCALE, bootstrap_bt, bradley_terry, elo, irt_2pl, outcomes, point_biserial
from ..frames import need, unpack, wide_correct
from ..registry import Param, Tool, register
from ..results import Result


def _elo_run(data, k_factor, n_boot, n_orders):
    df, truth = unpack(data)
    miss = [c for c in ("model_a", "model_b", "winner") if c not in df.columns]
    if miss:
        raise ValueError(f"missing column(s) {miss}")
    names, ia, ib, s = outcomes(df)
    M = len(names)
    bt = bradley_terry(ia, ib, s, M)
    lo, hi, B = bootstrap_bt(ia, ib, s, M, n_boot, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    elos = np.array([elo(ia, ib, s, M, k_factor, order=rng.permutation(len(s))) for _ in range(n_orders)])
    e_once = elo(ia, ib, s, M, k_factor)
    order = np.argsort(-bt)
    rank_lo = np.array([[np.sum(B[t] > B[t, m]) + 1 for m in range(M)] for t in range(len(B))])
    rows = []
    for m in order:
        row = [names[m], round(1000 + bt[m] * ELO_SCALE, 1), round(1000 + lo[m] * ELO_SCALE, 1),
               round(1000 + hi[m] * ELO_SCALE, 1), f"{int(np.quantile(rank_lo[:, m], .025))}-"
               f"{int(np.quantile(rank_lo[:, m], .975))}", round(e_once[m], 1), round(elos[:, m].mean(), 1),
               round(elos[:, m].std(), 1)]
        if "strength" in truth:
            ts = np.array([truth["strength"][n] for n in names])
            row.append(round(1000 + (ts[m] - ts.mean()) * ELO_SCALE, 1))
        rows.append(row)
    cols = ["model", "BT rating", "CI low", "CI high", "rank range", "Elo (file order)", "Elo (mean of shuffles)",
            "Elo SD over orders"] + (["true rating (sim)"] if "strength" in truth else [])
    res = Result(title="Ratings from pairwise preferences")
    res.metric("Models", M, help="Distinct models in the comparisons.")
    res.metric("Comparisons", len(s), help=f"Including {int(np.sum(s == 0.5))} ties (half a win to each side).")
    if "strength" in truth:
        ts = np.array([truth["strength"][n] for n in names])
        ts = ts - ts.mean()
        res.metric("Spearman BT vs truth", spearmanr(bt, ts).statistic, help="Rank agreement with the true order.")
        res.metric("Max BT error", float(np.max(np.abs(bt - ts)) * ELO_SCALE), unit="Elo pts",
                   help="Largest |estimated - true| rating, on the Elo scale (400 points = 10:1 odds).")
        res.metric("Truth inside CI", f"{int(np.sum((lo <= ts) & (ts <= hi)))}/{M}",
                   help="Models whose true rating lies in the 95% bootstrap interval.")
        res.metric("Spearman Elo vs truth", spearmanr(elos.mean(0), ts).statistic,
                   help="Same check for online Elo averaged over shuffled orders.")
    res.table("Ratings (Elo scale, 1000 = average)", cols, rows)
    ser = [{"name": "Bradley-Terry (95% CI)", "x": list(range(M)), "y": [r[1] for r in rows],
            "err": [(r[3] - r[2]) / 2 for r in rows], "kind": "scatter"},
           {"name": "Elo (mean of shuffles)", "x": [k + 0.15 for k in range(M)], "y": [r[6] for r in rows],
            "kind": "scatter"}]
    if "strength" in truth:
        ser.append({"name": "true", "x": [k - 0.15 for k in range(M)], "y": [r[-1] for r in rows], "kind": "scatter",
                    "color": "#ffffff"})
    res.plot("Ratings by model (ordered by BT)", ser, xlabel="model rank (table order)", ylabel="rating")
    wins = np.zeros((M, M))
    np.add.at(wins, (ia, ib), s)
    np.add.at(wins, (ib, ia), 1 - s)
    games = np.zeros((M, M))
    np.add.at(games, (ia, ib), 1)
    games += games.T
    rate = np.where(games > 0, wins / np.maximum(games, 1), np.nan)[np.ix_(order, order)]
    res.image("Head-to-head win rate", np.nan_to_num(rate, nan=0.5), "Row model's win rate against column model, "
              "both in table order.", cmap="diverging", vmin=0, vmax=1)
    res.note("Bradley-Terry uses all comparisons at once and does not depend on their order; online Elo does "
             "(see 'Elo SD over orders'). Overlapping rank ranges mean the ranking between those models is not "
             "settled.")
    return res


register(Tool(
    id="elo_bt", title="Elo and Bradley-Terry ratings", area="Rankings", level="routine",
    summary="Rank models from pairwise preference votes (human or judge) with Bradley-Terry maximum likelihood, "
            "bootstrap intervals and rank ranges, next to classic online Elo.",
    help="""**What it does.** Turns 'A beat B' judgements into a rating per model on the familiar Elo scale, with
95% intervals and plausible rank ranges.

**When to use it.** Arena-style comparisons, pairwise human preference studies, or pairwise LLM-judge results
across several models.

**How it works.** *Bradley-Terry*: P(i beats j) = p_i / (p_i + p_j). Strengths are fitted with Hunter's MM
algorithm, `p_i <- W_i / sum_j n_ij / (p_i + p_j)` (W = wins, ties = half a win; a tiny prior keeps undefeated
models finite), then shown as `1000 + 400 log10(p_i) - mean`. Intervals: percentile bootstrap over comparisons;
rank range: 2.5-97.5% of each model's rank across bootstrap fits. *Elo*: sequential updates
`r_i += K (s - E)`, `E = 1 / (1 + 10^((r_j - r_i)/400))`, which depend on game order; shown for the file order and
averaged over shuffles.

**Pitfalls.** Ratings are only comparable within one pool of comparisons. Unbalanced pairings (some pairs never
compared) weaken the intervals. Ties count as half a win to each side, so many uninformative ties pull ratings
together (on the demo, 8% random ties shrink the spread by roughly 10%). Judge biases carry straight into
ratings: check `judge_bias` first.

**On the demo data.** Six models with known log-strengths, 1500 random comparisons, 8% ties.""",
    input_kind="jsonl", run=_elo_run, demo=SJ.pairwise_demo,
    input_help="JSONL or CSV, one row per comparison: `model_a`, `model_b`, `winner` (a / b / tie, or the "
               "winning model's name).",
    params=[
        Param("k_factor", "Elo K-factor", "float", 16.0, "Step size of each online Elo update. Larger = faster "
              "reaction, noisier ratings.", 1, 64, 1),
        Param("n_boot", "Bootstrap resamples", "int", 200, "Bootstrap fits for the Bradley-Terry intervals.", 50,
              2000, 50),
        Param("n_orders", "Elo shuffles", "int", 50, "Random game orders averaged for the Elo column (shows the "
              "order dependence).", 1, 1000, 1),
    ],
    references=["Bradley RA, Terry ME (1952) Rank analysis of incomplete block designs I. Biometrika 39:324-345.",
                "Hunter DR (2004) MM algorithms for generalized Bradley-Terry models. Ann Stat 32:384-406.",
                "Elo AE (1978) The Rating of Chessplayers, Past and Present. Arco.",
                "Chiang W-L et al. (2024) Chatbot Arena: an open platform for evaluating LLMs by human preference. "
                "ICML 2024."],
    tags=["Elo", "Bradley-Terry", "ranking", "arena", "pairwise"],
))


# ---- item response theory --------------------------------------------------------------------------------------

def _irt_run(data, easy_p, min_disc):
    df, truth = unpack(data)
    df = need(df, ["item_id", "model", "correct"])
    W = wide_correct(df)
    Y = (W.T.to_numpy() >= 0.5).astype(float)
    Y[np.isnan(W.T.to_numpy())] = np.nan
    if Y.shape[0] < 5 or Y.shape[1] < 5:
        raise ValueError("IRT needs at least 5 models and 5 items (ideally 30+ models)")
    fit = irt_2pl(Y)
    pb = point_biserial(Y)
    pc = np.nanmean(Y, 0)
    items, models = list(W.index), list(W.columns)
    easy = pc >= easy_p
    hard = pc <= 1 - easy_p
    broken = pb < min_disc
    res = Result(title="Item response theory (2PL)")
    res.metric("Models x items", f"{len(models)} x {len(items)}", help="Rows and columns of the response matrix.")
    res.metric("Fit converged", "yes" if fit["converged"] else "no", help="L-BFGS reached its tolerance.")
    res.metric("Too easy", int(easy.sum()), help=f"Items answered correctly by >= {easy_p:.0%} of models: they "
               "do not separate models.")
    res.metric("Too hard", int(hard.sum()), help=f"Items answered correctly by <= {1 - easy_p:.0%} of models.")
    res.metric("Suspect items", int(broken.sum()), help=f"Item-rest correlation below {min_disc}: stronger models "
               "do worse on them, often a wrong answer key or an ambiguous question.")
    if "theta" in truth:
        ok = np.ones(len(items), bool)
        ok[truth["broken"]] = False
        mi = np.array([int(m.split("-")[1]) for m in models])
        ii = np.array([int(i[1:]) for i in items])
        res.metric("Corr. ability vs truth", pearsonr(fit["theta"], truth["theta"][mi]).statistic,
                   help="Pearson correlation of estimated and true model ability.")
        okk = ok[ii] & ~np.isin(ii, truth["easy"])
        res.metric("Corr. difficulty vs truth", pearsonr(fit["b"][okk], truth["b"][ii][okk]).statistic,
                   help="Over items with a correct key and not extremely easy (whose difficulty is barely "
                        "identified).")
        res.metric("Corr. discrimination vs truth", pearsonr(fit["a"][okk], truth["a"][ii][okk]).statistic,
                   help="Discrimination is the hardest parameter to recover with few models.")
        planted = set(truth["broken"])
        found = set(ii[broken])
        res.metric("Broken items found", f"{len(found & planted)}/{len(planted)}",
                   help=f"Planted wrong-key items flagged ({len(found - planted)} false flags).")
    order = np.argsort(fit["b"])
    rows = [[items[i], round(pc[i], 3), round(fit["b"][i], 3), round(fit["a"][i], 3), round(pb[i], 3),
             "broken?" if broken[i] else ("too easy" if easy[i] else ("too hard" if hard[i] else ""))]
            for i in order]
    res.table("Items (sorted by difficulty)", ["item", "p correct", "difficulty b", "discrimination a",
                                               "item-rest corr", "flag"], rows)
    mo = np.argsort(-fit["theta"])
    res.table("Model ability", ["model", "ability theta", "raw accuracy"],
              [[models[m], round(fit["theta"][m], 3), round(float(np.nanmean(Y[m])), 3)] for m in mo])
    if "theta" in truth:
        res.plot("Estimated vs true difficulty", [
            {"name": "items", "x": truth["b"][ii][ok[ii]], "y": fit["b"][ok[ii]], "kind": "scatter"},
            {"name": "y = x", "x": [-4.5, 3], "y": [-4.5, 3], "kind": "line", "dash": True}],
            xlabel="true difficulty b", ylabel="estimated b")
    th = np.linspace(-3, 3, 60)
    pick = [order[len(order) // 6], order[len(order) // 2], order[5 * len(order) // 6]]
    res.plot("Item characteristic curves (easy, medium, hard item)", [
        {"name": items[i], "x": th, "y": expit(fit["a"][i] * (th - fit["b"][i])), "kind": "line"} for i in pick],
        xlabel="model ability theta", ylabel="P(correct)")
    res.note("Use the flags to clean the set: check the key of 'broken?' items, drop or replace 'too easy' ones, and "
             "prefer high-discrimination items when building a short version of the benchmark.")
    return res


register(Tool(
    id="irt_2pl", title="Item response theory (2PL)", area="Rankings", level="advanced",
    summary="Fit a two-parameter logistic IRT model to a models x items correctness matrix: item difficulty and "
            "discrimination, model ability, and flags for too-easy or broken items.",
    help="""**What it does.** Explains each correct/incorrect outcome by a model ability and two item properties,
and uses them to rank models and audit items.

**When to use it.** You have results for many models (or checkpoints, or prompts) on the same items and want to
know which items are informative, which are broken, and how to shorten a benchmark without losing ranking power.

**How it works.** `P(model j correct on item i) = 1 / (1 + exp(-a_i (theta_j - b_i)))`: theta = ability,
b = difficulty (the ability with 50% success), a = discrimination (how sharply success rises with ability).
Fitted by penalised joint maximum likelihood (weak Gaussian priors on theta, log a and b; L-BFGS with analytic
gradients); abilities are standardised to mean 0, SD 1. *Item-rest correlation* (point-biserial of the item with
the total score of the other items) below a threshold flags items that stronger models fail more often.

**Pitfalls.** With few models (< 20) item parameters are poorly determined; discrimination needs the most data.
Joint ML is slightly biased; it is used here for speed and transparency (marginal ML is the textbook choice).
Items everyone gets right have undetermined difficulty.

**On the demo data.** 40 simulated models x 120 items from a 2PL model; 8 items are trivially easy and 6 have a
wrong answer key (outcomes flipped).""",
    input_kind="jsonl", run=_irt_run, demo=SS.irt_demo,
    input_help="JSONL or CSV, one row per (item, model): `item_id`, `model`, `correct` (0/1). Missing pairs are "
               "allowed.",
    params=[
        Param("easy_p", "Too-easy threshold", "float", 0.95, "Flag items solved by at least this share of models "
              "(and too hard if solved by at most 1 minus it).", 0.5, 1.0, 0.01),
        Param("min_disc", "Suspect-item threshold", "float", 0.0, "Flag items whose item-rest correlation is below "
              "this value (0 = stronger models do no better on it).", -1, 0.5, 0.05),
    ],
    references=["Birnbaum A (1968) Some latent trait models and their use in inferring an examinee's ability. In "
                "Lord FM, Novick MR, Statistical Theories of Mental Test Scores. Addison-Wesley.",
                "Lalor JP, Wu H, Yu H (2016) Building an evaluation scale using item response theory. EMNLP 2016.",
                "Polo FM et al. (2024) tinyBenchmarks: evaluating LLMs with fewer examples. ICML 2024."],
    tags=["IRT", "difficulty", "discrimination", "item analysis", "benchmark"],
))
