"""Synthetic data for robustness and data-quality tools: paraphrase sensitivity with known per-paraphrase effects,
an item set plus a text corpus with planted contamination, and an eval set with planted quality problems."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from .synth_items import FILLER_WORDS, STEMS, mc_items, random_questions
from .synth_stats import offset_for

PARA = {"model-alpha": 0.15, "model-beta": 0.5, "model-gamma": 1.0}  # SD of paraphrase effects (logit scale)


def paraphrase_demo(seed=0, n_items=150, n_para=6, acc=0.7, item_sd=1.5):
    """Each item asked in n_para paraphrases; paraphrase k shifts the model's logit by e_k ~ N(0, sd_model)."""
    rng = np.random.default_rng(seed)
    diff = rng.normal(0, item_sd, n_items)
    rows, truth = [], {}
    for m, sd in PARA.items():
        mu = offset_for(acc, item_sd)
        e = rng.normal(0, sd, n_para)
        e -= e.mean()
        p = expit(mu - diff[:, None] + e[None, :])
        y = rng.random(p.shape) < p
        rows += [dict(item_id=f"q{i:03d}", model=m, paraphrase=f"p{k}", correct=int(y[i, k]))
                 for i in range(n_items) for k in range(n_para)]
        P = expit(mu - rng.normal(0, item_sd, 100000)[:, None] + e[None, :]).mean(0)
        truth[m] = {"sd": sd, "para_acc": P, "spread_sd": float(P.std(ddof=1))}
    return {"df": pd.DataFrame(rows), "truth": {"models": truth}}


def _filler(rng, n_words):
    return " ".join(rng.choice(FILLER_WORDS, n_words))


def contamination_demo(seed=0, n_items=80, n_docs=300, n_verbatim=12, n_edited=8):
    """Eval items and a corpus of filler documents. `n_verbatim` items are pasted into documents unchanged,
    `n_edited` with 15% of their words replaced; many documents also contain short generic phrases that items share
    (the question stems), which fool short n-grams."""
    rng = np.random.default_rng(seed)
    items = random_questions(n_items, seed + 1000)  # separate stream from the corpus filler
    docs = [_filler(rng, int(rng.integers(60, 140))) for _ in range(n_docs)]
    common = STEMS
    for d in range(n_docs):
        if rng.random() < 0.5:
            w = docs[d].split()
            k = int(rng.integers(0, len(w)))
            docs[d] = " ".join(w[:k] + [str(rng.choice(common))] + w[k:])
    label = np.zeros(n_items, int)
    pick = rng.choice(n_items, n_verbatim + n_edited, replace=False)
    for r, i in enumerate(pick):
        text = items[i]
        if r >= n_verbatim:
            w = text.split()
            for j in rng.choice(len(w), max(1, int(0.15 * len(w))), replace=False):
                w[j] = str(rng.choice(FILLER_WORDS))
            text = " ".join(w)
            label[i] = 2
        else:
            label[i] = 1
        d = int(rng.integers(n_docs))
        docs[d] = docs[d] + " " + text  # appended, so a later insertion cannot split it
    rows = [dict(kind="item", id=f"item{i:03d}", text=t) for i, t in enumerate(items)]
    rows += [dict(kind="corpus", id=f"doc{d:04d}", text=t) for d, t in enumerate(docs)]
    return {"df": pd.DataFrame(rows), "truth": {"label": label}}  # 0 clean, 1 verbatim, 2 edited


def evalset_demo(seed=0, n=240, n_exact=10, n_near=12, n_conflict=5, n_empty=3):
    """A multiple-choice + short-answer eval set with planted problems: exact duplicates (case/punctuation
    changes), near-duplicates (one word changed), conflicting keys among near-duplicates, empty answers, and an
    answer-letter imbalance (A over-represented)."""
    rng = np.random.default_rng(seed)
    base = []
    n_mc = len(mc_items(seed))
    for k, qtext in enumerate(random_questions(n - n_mc - n_exact - n_near, seed + 1)):
        base.append(dict(question=qtext, answer=str(rng.choice(["increases", "decreases", "no change"])),
                         category=["mechanism", "methods", "data analysis"][k % 3]))
    for it in mc_items(seed):
        key = "A" if rng.random() < 0.5 else it["key"]  # imbalance
        opts = " ".join(f"({k}) {v}" for k, v in it["options"].items())
        base.append(dict(question=f"{it['question']} {opts}", answer=key, category="multiple choice"))
    rows = [dict(item_id=f"e{i:04d}", **b) for i, b in enumerate(base)]
    truth_exact, truth_near, truth_conf = [], [], []
    src = rng.choice(len(base), n_exact + n_near, replace=False)
    for r, s in enumerate(src):
        b = dict(base[s])
        if r < n_exact:
            b["question"] = b["question"].upper().rstrip("?.") + " ?"
            truth_exact.append((rows[s]["item_id"], f"e{len(rows):04d}"))
        else:
            w = b["question"].split()
            j = int(rng.integers(len(w)))
            w[j] = "the" if w[j] != "the" else "a"
            b["question"] = " ".join(w)
            truth_near.append((rows[s]["item_id"], f"e{len(rows):04d}"))
            if r < n_exact + n_conflict:
                b["answer"] = b["answer"] + "0" if b["category"] != "multiple choice" else \
                    ("B" if b["answer"] != "B" else "C")
                truth_conf.append((rows[s]["item_id"], f"e{len(rows):04d}"))
        rows.append(dict(item_id=f"e{len(rows):04d}", **b))
    empty = rng.choice(len(rows), n_empty, replace=False)
    for k in empty:
        rows[k]["answer"] = ""
    return {"df": pd.DataFrame(rows), "truth": {"exact": truth_exact, "near": truth_near, "conflict": truth_conf,
                                                "empty": [rows[k]["item_id"] for k in empty]}}
