"""Robustness and data-quality tools: prompt (paraphrase) sensitivity, benchmark contamination by n-gram overlap,
and an eval-set quality report (duplicates, near-duplicates, conflicting keys, balance, lengths)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .. import synth_data as SD
from ..core_text import near_duplicate_pairs, normalise, word_ngrams
from ..frames import as01, need, unpack
from ..registry import Param, Tool, register
from ..results import Result


# ---- prompt sensitivity ----------------------------------------------------------------------------------------

def cochran_q(X):
    """Cochran's Q test that k paired binary outcomes (items x conditions) share the same success rate."""
    X = np.asarray(X, float)
    k = X.shape[1]
    C, R, N = X.sum(0), X.sum(1), X.sum()
    den = k * N - np.sum(R ** 2)
    if den <= 0:
        return 0.0, 1.0
    q = (k - 1) * (k * np.sum(C ** 2) - N ** 2) / den
    return float(q), float(stats.chi2.sf(q, k - 1))


def sensitivity(X):
    """Per-paraphrase accuracy, observed SD across paraphrases, SD corrected for item-level sampling noise,
    share of items whose outcome flips between paraphrases, Cochran's Q p-value. X: items x paraphrases (0/1)."""
    n, k = X.shape
    acc = X.mean(0)
    pi = X.mean(1)
    noise_var = np.mean(k / (k - 1) * pi * (1 - pi)) / n
    var = acc.var(ddof=1)
    return {"acc": acc, "sd": float(np.sqrt(var)), "sd_corrected": float(np.sqrt(max(0.0, var - noise_var))),
            "flip": float(np.mean((pi > 0) & (pi < 1))), "range": float(acc.max() - acc.min()),
            "q": cochran_q(X)}


def _sens_run(data, para_col):
    df, truth = unpack(data)
    df = need(df, ["item_id", "model", "correct"])
    if para_col not in df.columns:
        raise ValueError(f"no column {para_col!r} naming the paraphrase / prompt template")
    df["_y"] = as01(df["correct"])
    res = Result(title="Prompt sensitivity")
    rows, ser, best = [], [], {}
    paras = sorted(df[para_col].astype(str).unique())
    for m, g in df.groupby("model", sort=False):
        W = g.pivot_table(index="item_id", columns=para_col, values="_y", aggfunc="mean").reindex(columns=paras)
        X = (W.dropna().to_numpy() >= 0.5).astype(float)
        if X.shape[0] < 2 or X.shape[1] < 2:
            raise ValueError("need at least 2 items answered under at least 2 paraphrases")
        s = sensitivity(X)
        row = [m, X.shape[0], round(float(X.mean()), 4), round(float(s["acc"].min()), 4),
               round(float(s["acc"].max()), 4), round(s["range"], 4), round(s["sd"], 4), round(s["sd_corrected"], 4),
               round(s["flip"], 4), round(s["q"][1], 5)]
        if "models" in truth:
            row.append(round(truth["models"][m]["spread_sd"], 4))
        rows.append(row)
        ser.append({"name": m, "x": list(range(len(paras))), "y": s["acc"], "kind": "line"})
        for p, a in zip(paras, s["acc"]):
            best.setdefault(p, []).append((a, m))
    cols = ["model", "items", "mean accuracy", "worst paraphrase", "best paraphrase", "range", "SD across "
            "paraphrases", "SD (noise-corrected)", "items that flip", "Cochran Q p"]
    if "models" in truth:
        cols.append("true SD (sim)")
        res.metric("Max |corrected SD - true SD|", max(abs(r[7] - r[10]) for r in rows),
                   help="Largest error of the noise-corrected spread over models (simulation truth).")
    winners = {max(v)[1] for v in best.values()}
    res.metric("Largest range", max(r[5] for r in rows), help="Biggest best-minus-worst paraphrase accuracy gap of "
               "any model.")
    res.metric("Different winners", len(winners), help="Number of different models that come out best under some "
               "paraphrase. More than 1 = the ranking depends on the prompt.")
    res.table("Sensitivity per model", cols, rows)
    res.plot("Accuracy under each paraphrase", ser, xlabel="paraphrase (" + ", ".join(
        f"{i} = {p}" for i, p in enumerate(paras)) + ")", ylabel="accuracy")
    res.note("Report the mean over paraphrases with the spread, not the best prompt. Cochran's Q tests whether the "
             "paraphrases really differ (small p) or the spread is just item noise.")
    return res


register(Tool(
    id="prompt_sensitivity", title="Prompt sensitivity across paraphrases", area="Robustness & data quality",
    level="advanced",
    summary="How much does accuracy change when the same questions are worded differently? Spread across "
            "paraphrases with a noise correction, item flip rate, Cochran's Q and ranking stability.",
    help="""**What it does.** Measures how strongly each model's score depends on the prompt wording, separating
real paraphrase effects from the noise of a finite item set.

**When to use it.** Before claiming one model beats another on a benchmark with a single prompt template; when
choosing a prompt format; when evaluating robustness to rewording.

**How it works.** For items x paraphrases outcome matrix X: accuracy per paraphrase, its SD and range. Even with
no paraphrase effect the per-paraphrase accuracies differ because each item is a coin flip; that noise variance
is about mean_i[k/(k-1) p_i (1 - p_i)] / n (p_i = item's success share across paraphrases) and is subtracted
before taking the square root. *Flip rate*: share of items right under some paraphrases and wrong under others.
*Cochran's Q* tests equal success rates across the k related samples (chi-square, k-1 df).

**Pitfalls.** Paraphrases must keep the meaning and the answer; check a sample by hand. With few items the
corrected SD is itself uncertain. A high flip rate can come from sampling randomness (temperature > 0) rather
than wording; fix the seed or use temperature 0 to separate the two.

**On the demo data.** Three simulated models answer 150 items under 6 paraphrases whose effects have SD 0.15,
0.5 and 1.0 on the logit scale; the true spread of their population accuracies is known.""",
    input_kind="jsonl", run=_sens_run, demo=SD.paraphrase_demo,
    input_help="JSONL or CSV: `item_id`, `model`, `correct` and a paraphrase column (default `paraphrase`) naming "
               "the prompt variant.",
    params=[Param("para_col", "Paraphrase column", "str", "paraphrase", "Column naming the prompt variant / "
                  "template used for each response.")],
    references=["Cochran WG (1950) The comparison of percentages in matched samples. Biometrika 37:256-266.",
                "Sclar M, Choi Y, Tsvetkov Y, Suhr A (2024) Quantifying language models' sensitivity to spurious "
                "features in prompt design. ICLR 2024.",
                "Mizrahi M et al. (2024) State of what art? A call for multi-prompt LLM evaluation. TACL 12:933-949."],
    tags=["robustness", "paraphrase", "prompt", "Cochran Q"],
))


# ---- contamination ---------------------------------------------------------------------------------------------

def overlap_scores(items, corpus, n):
    """Per item: share of its word n-grams found anywhere in the corpus, and the longest matched span in words."""
    bank = set()
    for d in corpus:
        bank |= word_ngrams(d, n)
    frac, span = np.zeros(len(items)), np.zeros(len(items), int)
    for i, t in enumerate(items):
        w = normalise(t, articles=False, prefix=False).split()
        if len(w) < n:
            g = [" ".join(w)]
        else:
            g = [" ".join(w[j:j + n]) for j in range(len(w) - n + 1)]
        hit = np.array([x in bank for x in g])
        frac[i] = hit.mean() if len(hit) else 0.0
        run = best = 0
        for h in hit:
            run = run + 1 if h else 0
            best = max(best, run)
        span[i] = best + n - 1 if best else 0
    return frac, span


def _split(df):
    df = need(df, ["kind", "text"])
    if "id" not in df.columns:
        df["id"] = [f"row{i}" for i in range(len(df))]
    kind = df["kind"].astype(str).str.lower()
    items, corpus = df[kind == "item"], df[kind != "item"]
    if len(items) == 0 or len(corpus) == 0:
        raise ValueError("need rows with kind=item and rows with kind=corpus")
    return items, corpus


def _contam_run(data, n, threshold):
    df, truth = unpack(data)
    items, corpus = _split(df)
    frac, span = overlap_scores(items["text"].tolist(), corpus["text"].tolist(), n)
    flag = frac >= threshold
    res = Result(title=f"Contamination check ({n}-gram overlap)")
    res.metric("Items flagged", int(flag.sum()), help=f"Items with at least {threshold:.0%} of their {n}-grams in "
               "the corpus.")
    res.metric("Items checked", len(items), help=f"Against {len(corpus)} corpus documents.")
    if "label" in truth:
        lab = truth["label"] > 0
        tp = int(np.sum(flag & lab))
        res.metric("Recall (planted)", tp / max(lab.sum(), 1), help="Share of planted contaminated items flagged.")
        res.metric("Precision", tp / max(flag.sum(), 1), help="Share of flagged items that were really planted.")
        res.metric("Recall, edited copies", float(np.mean(flag[truth["label"] == 2])),
                   help="Planted copies with 15% of words changed are harder to catch.")
        rows = []
        for nn in (3, 5, 8, 13):
            f2, _ = overlap_scores(items["text"].tolist(), corpus["text"].tolist(), nn)
            fl = f2 >= threshold
            rows.append([nn, int(fl.sum()), round(float(np.mean(fl[lab])), 3),
                         round(float(np.sum(fl & lab) / max(fl.sum(), 1)), 3),
                         round(float(np.mean(fl[truth["label"] == 2])), 3)])
        res.table(f"Effect of n (threshold {threshold})", ["n", "flagged", "recall", "precision", "recall edited"],
                  rows, caption="Short n-grams match generic phrases (false flags); long ones miss edited copies.")
        e = np.linspace(0, 1, 11)
        res.plot("Overlap: clean vs planted items", [
            {"name": "clean", "x": (e[:-1] + e[1:]) / 2, "y": np.histogram(frac[~lab], e)[0], "kind": "bar"},
            {"name": "planted", "x": (e[:-1] + e[1:]) / 2, "y": np.histogram(frac[lab], e)[0], "kind": "bar"}],
            xlabel=f"share of item {n}-grams found in corpus", ylabel="items")
    o = np.argsort(-frac)
    res.table("Items by overlap", ["id", "overlap", "longest match (words)", "flagged", "text"],
              [[items["id"].iloc[i], round(frac[i], 3), int(span[i]), "yes" if flag[i] else "",
                items["text"].iloc[i][:120]] for i in o[:60]])
    res.note("A flag means the text (or most of it) appears in the corpus, not that a model memorised it. Pair this "
             "with a performance check: do models score higher on flagged items than on clean ones?")
    return res


register(Tool(
    id="contamination", title="Benchmark contamination check (n-gram overlap)", area="Robustness & data quality",
    level="advanced",
    summary="Flag eval items whose text appears in a supplied corpus (e.g. a training-data sample or web crawl) by "
            "word n-gram overlap; no model or perplexity needed.",
    help="""**What it does.** For each eval item, measures what share of its word n-grams occur in a reference corpus
and how long the longest matching stretch is, and flags likely leaked items.

**When to use it.** Before trusting a benchmark score when you have (a sample of) the training data, a crawl, or
public sources where the questions may have been posted; when building a new eval from published material.

**How it works.** Texts are normalised (lower case, no punctuation) and split into words. All n-grams of the
corpus go into a hash set; an item's overlap = matched n-grams / item n-grams. Items shorter than n words are
matched whole. Flag when overlap >= threshold. GPT-3's analysis used 13-grams on long documents; short questions
need smaller n.

**Pitfalls.** Too small n matches generic phrasing ("what is the final concentration") and floods you with false
flags; too large n misses paraphrased or lightly edited copies. Templated items share long phrases with each
other, not with the corpus, so they are not flagged here. Absence of overlap is not proof of cleanliness (the
corpus may be incomplete; translations and paraphrases evade n-grams).

**On the demo data.** 80 generated items and 300 filler documents; 12 items pasted verbatim and 8 with 15% of
their words changed, plus generic question phrases scattered through half the documents.""",
    input_kind="jsonl", run=_contam_run, demo=SD.contamination_demo,
    input_help="JSONL or CSV with `kind` (item or corpus), `id` and `text`: eval items and corpus documents in one "
               "file.",
    params=[
        Param("n", "n-gram length", "int", 6, "Words per n-gram. Shorter catches edited copies but also generic "
              "phrasing.", 2, 30, 1, unit="words"),
        Param("threshold", "Flag threshold", "float", 0.3, "Minimum share of an item's n-grams found in the corpus "
              "for it to be flagged.", 0.01, 1.0, 0.01),
    ],
    references=["Brown TB et al. (2020) Language models are few-shot learners. NeurIPS 2020 (Appendix C, 13-gram "
                "overlap analysis).",
                "Magar I, Schwartz R (2022) Data contamination: from memorization to exploitation. ACL 2022.",
                "Sainz O et al. (2023) NLP evaluation in trouble: on the need to measure LLM data contamination for "
                "each benchmark. Findings of EMNLP 2023."],
    tags=["contamination", "n-gram", "leakage", "memorisation"],
))


# ---- eval-set quality --------------------------------------------------------------------------------------------

def _qc_run(data, threshold, shingle_k):
    df, truth = unpack(data)
    df = need(df, ["item_id", "question", "answer"])
    q = df["question"].fillna("").astype(str).tolist()
    ans = df["answer"].fillna("").astype(str)
    ids = df["item_id"].astype(str).tolist()
    norm = [normalise(x) for x in q]
    groups = pd.Series(range(len(q))).groupby(norm).apply(list)
    exact = [(ids[g[0]], ids[j]) for g in groups for j in g[1:] if len(g) > 1]
    near = [(i, j, jac) for i, j, jac in near_duplicate_pairs(q, threshold, shingle_k) if norm[i] != norm[j]]
    conflicts = [(ids[i], ids[j]) for g in groups if len(g) > 1 for i in g for j in g
                 if i < j and normalise(ans[i]) != normalise(ans[j])]
    conflicts += [(ids[i], ids[j]) for i, j, _ in near if normalise(ans[i]) != normalise(ans[j])]
    empty = [ids[i] for i in range(len(q)) if not ans[i].strip() or not q[i].strip()]
    res = Result(title="Eval-set quality report")
    res.metric("Items", len(q), help="Rows in the file.")
    res.metric("Exact duplicates", len(exact), help="Pairs identical after normalisation (case, punctuation, "
               "articles).")
    res.metric("Near-duplicates", len(near), help=f"Pairs with character-shingle Jaccard >= {threshold} (MinHash "
               "candidates, verified exactly).")
    res.metric("Conflicting keys", len(conflicts), help="Duplicate or near-duplicate pairs with different answers.")
    res.metric("Missing question/answer", len(empty), help="Rows with an empty question or answer.")
    if "near" in truth:
        npairs = {tuple(sorted((ids[i], ids[j]))) for i, j, _ in near} | {tuple(sorted(p)) for p in exact}
        planted = {tuple(sorted(p)) for p in truth["near"] + truth["exact"]}
        res.metric("Duplicate recall (planted)", len(npairs & planted) / len(planted),
                   help="Share of planted duplicate and near-duplicate pairs found.")
        res.metric("Conflict recall (planted)", len({tuple(sorted(p)) for p in conflicts} &
                                                    {tuple(sorted(p)) for p in truth["conflict"]}) /
                   max(len(truth["conflict"]), 1), help="Share of planted conflicting-key pairs found.")
        res.metric("Extra pairs", len(npairs - planted), help="Duplicate pairs found that were not planted (may be "
                   "genuine look-alikes from the item generator; inspect them).")
    res.table("Duplicate and near-duplicate pairs", ["item A", "item B", "type", "similarity", "answer A",
                                                     "answer B", "question A"],
              [[a, b, "exact", 1.0, ans[ids.index(a)], ans[ids.index(b)], q[ids.index(a)][:90]] for a, b in exact] +
              [[ids[i], ids[j], "near", round(jac, 3), ans[i], ans[j], q[i][:90]] for i, j, jac in near])
    letters = ans.str.strip().str.upper()
    mc = letters[letters.str.fullmatch(r"[A-E]")]
    if len(mc) >= 10:
        cnt = mc.value_counts().sort_index()
        p = stats.chisquare(cnt.values).pvalue
        res.metric("Answer-letter balance p", p, help="Chi-square test that the correct letters are uniformly "
                   "spread. Small p: a model that always picks the common letter scores above chance.")
        res.plot("Correct option letters", [{"name": "items", "x": list(range(len(cnt))), "y": cnt.values,
                                             "kind": "bar"}],
                 xlabel=" ".join(f"{i}={k}" for i, k in enumerate(cnt.index)), ylabel="items")
    if "category" in df.columns:
        c = df["category"].astype(str).value_counts()
        res.table("Categories", ["category", "items", "share"], [[k, int(v), round(v / len(df), 3)]
                                                                 for k, v in c.items()])
    L = np.array([len(x.split()) for x in q])
    q1, q3 = np.percentile(L, [25, 75])
    out = np.nonzero((L > q3 + 3 * (q3 - q1)) | (L < 3))[0]
    h, e = np.histogram(L, bins=min(30, max(5, len(set(L)))))
    res.plot("Question length", [{"name": "items", "x": (e[:-1] + e[1:]) / 2, "y": h, "kind": "bar"}],
             xlabel="words", ylabel="items")
    res.table("Length outliers and empty rows", ["item_id", "words", "question", "answer"],
              [[ids[i], int(L[i]), q[i][:100], ans[i]] for i in out] +
              [[x, int(L[ids.index(x)]), q[ids.index(x)][:100], ans[ids.index(x)]] for x in empty])
    res.note("Fix in this order: missing answers and conflicting keys (they make the eval wrong), then duplicates "
             "(they over-weight some questions and leak between train and test splits), then balance.")
    return res


register(Tool(
    id="eval_set_qc", title="Eval-set quality report", area="Robustness & data quality", level="routine",
    summary="Audit a question set before using it: exact and near-duplicates (shingling + MinHash), conflicting "
            "answer keys, missing answers, option-letter balance, categories and length outliers.",
    help="""**What it does.** Runs the checks every new or inherited eval set needs and lists the offending items.

**When to use it.** Building an eval from several sources, merging question banks, splitting train/test, or
before publishing a benchmark.

**How it works.** *Exact duplicates*: identical after normalisation. *Near-duplicates*: each question becomes a
set of character k-shingles; MinHash signatures (64 hash functions) and locality-sensitive hashing (16 bands)
propose candidate pairs cheaply, and each candidate is verified with the exact Jaccard similarity
|A n B| / |A u B|. *Conflicts*: duplicate or near-duplicate pairs whose normalised answers differ. *Balance*:
chi-square test of correct option letters against uniform. *Length*: Tukey outliers (beyond Q3 + 3 IQR) and very
short questions.

**Pitfalls.** Templated numeric questions differ only in their numbers and can look like near-duplicates (lower
`threshold` flags more of them); decide whether they count as duplicates for your purpose. LSH can miss pairs just
above the threshold (it is probabilistic); lower the threshold a little to be safe.

**On the demo data.** 240 generated items with 10 exact duplicates (case and punctuation changed), 12 near-
duplicates (one word changed), 5 of them with a different answer, 3 empty answers and an over-represented
letter A among multiple-choice keys.""",
    input_kind="jsonl", run=_qc_run, demo=SD.evalset_demo,
    input_help="JSONL or CSV: `item_id`, `question`, `answer`; optional `category`.",
    params=[
        Param("threshold", "Near-duplicate Jaccard", "float", 0.8, "Minimum shingle Jaccard similarity for two "
              "questions to count as near-duplicates.", 0.3, 1.0, 0.01),
        Param("shingle_k", "Shingle size", "int", 5, "Characters per shingle. Smaller = more tolerant of word "
              "changes.", 2, 12, 1, unit="chars"),
    ],
    references=["Broder AZ (1997) On the resemblance and containment of documents. Compression and Complexity of "
                "Sequences:21-29.",
                "Leskovec J, Rajaraman A, Ullman JD (2014) Mining of Massive Datasets, ch. 3. Cambridge Univ Press.",
                "Lee K et al. (2022) Deduplicating training data makes language models better. ACL 2022."],
    tags=["deduplication", "MinHash", "data quality", "answer key"],
))
