"""Scoring tools that decide right/wrong per response: exact / normalised match, numeric answers with units and
tolerance, and multiple-choice letter extraction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import synth_scoring as S
from ..core_stats import wilson
from ..core_text import extract_choice, first_letter_naive, normalise
from ..core_units import numeric_match
from ..frames import need, unpack
from ..registry import Param, Tool, register
from ..results import Result

def scored_table(res, df, extra=()):
    """Every response with its 0/1 verdict as `correct`: the saved CSV feeds accuracy_ci, paired_compare, etc."""
    cols = ["item_id", "model", "score", *extra, "response"]
    res.table("Scored responses (CSV feeds the statistics tools)", ["item_id", "model", "correct", *extra, "response"],
              df[cols].to_numpy().tolist(), max_rows=20000)


RESP_HELP = ("JSONL or CSV, one row per response: `item_id`, `model`, `response`, `reference` (gold answer). "
             "Extra columns are ignored.")


def _per_model(df, col, truth=None):
    rows = []
    for m, g in df.groupby("model", sort=False):
        k, n = g[col].sum(), len(g)
        lo, hi = wilson(k, n)
        row = [m, n, round(k / n, 4), round(float(lo), 4), round(float(hi), 4)]
        if truth is not None:
            row.append(truth.get(m))
        rows.append(row)
    return rows


# ---- exact / normalised match ---------------------------------------------------------------------------------

def score_exact(responses, references, mode="normalised", alias_sep="|"):
    """1/0 per response. mode: exact (string equality after strip), normalised (SQuAD normalisation), contains
    (normalised reference appears inside the normalised response). `alias_sep` splits several accepted answers."""
    out = np.zeros(len(responses), int)
    for k, (r, ref) in enumerate(zip(responses, references)):
        golds = [g for g in (str(ref).split(alias_sep) if alias_sep else [str(ref)]) if g.strip()]
        if mode == "exact":
            out[k] = any(str(r).strip() == g.strip() for g in golds)
        elif mode == "contains":
            nr = f" {normalise(r)} "
            out[k] = any(f" {normalise(g)} " in nr for g in golds)
        else:
            out[k] = any(normalise(r) == normalise(g) for g in golds)
    return out


def _exact_run(data, mode, alias_sep):
    df, truth = unpack(data)
    df = need(df, ["item_id", "model", "response", "reference"])
    df["score"] = score_exact(df["response"].astype(str), df["reference"].astype(str), mode, alias_sep)
    res = Result(title=f"Answer matching ({mode})")
    res.metric("Accuracy", df["score"].mean(), help="Mean score over all responses and models.")
    acc = {}
    if "correct" in truth:
        t = truth["correct"]
        res.metric("Agreement with truth", np.mean(df["score"].to_numpy() == t),
                   help="Fraction of responses where the scorer's verdict equals the known true correctness.")
        for name in ("exact", "normalised", "contains"):
            acc[name] = score_exact(df["response"].astype(str), df["reference"].astype(str), name, alias_sep)
        fn = np.mean((df["score"].to_numpy() == 0) & (t == 1))
        fp = np.mean((df["score"].to_numpy() == 1) & (t == 0))
        res.metric("Missed correct answers", fn, help="Share of responses that were right but scored wrong.")
        res.metric("False credit", fp, help="Share of responses that were wrong but scored right.")
    cols = ["model", "n", "accuracy", "Wilson low", "Wilson high"]
    rows = _per_model(df, "score")
    if acc:
        cols += ["true accuracy (sim)", "exact", "normalised", "contains", "truth (sample)"]
        for r in rows:
            g = (df["model"] == r[0]).to_numpy()
            r += [truth["accuracy"][r[0]]] + [round(acc[k][g].mean(), 4) for k in acc] + \
                 [round(truth["correct"][g].mean(), 4)]
        res.plot("Accuracy by scoring rule", [
            {"name": name, "x": list(range(len(rows))), "y": [r[cols.index(name)] for r in rows], "kind": "bar"}
            for name in ("exact", "normalised", "contains", "truth (sample)")],
            xlabel="model (0 = " + ", ".join(f"{i} = {r[0]}" for i, r in enumerate(rows)) + ")",
            ylabel="accuracy", caption="Strict exact match under-counts correct answers written with different "
                                       "case, punctuation or a lead-in; 'contains' can over-credit.")
    res.table("Per model", cols, rows)
    wrong = df[df["score"] == 0].head(40)
    res.table("Responses scored wrong (first 40)", ["item_id", "model", "response", "reference"],
              wrong[["item_id", "model", "response", "reference"]].to_numpy().tolist())
    scored_table(res, df)
    res.note("Read the 'scored wrong' table before trusting any accuracy: if correct answers appear there, the "
             "scorer (not the model) is the problem. Add accepted aliases to the reference with `|`.")
    return res


register(Tool(
    id="exact_match", title="Exact and normalised answer matching", area="Scoring", level="routine",
    summary="Score short answers against a reference with exact, normalised (SQuAD-style) or contains matching.",
    help="""**What it does.** Marks each response right or wrong by comparing it with the reference answer, after
optional normalisation, and reports accuracy per model with Wilson intervals.

**When to use it.** Short factual answers with one canonical form (a named organelle, a gene, a unit). For numbers
use `numeric_match`; for multiple choice use `mc_extract`; for sentences use `text_similarity` or a rubric.

**How it works.** `normalised` applies the SQuAD recipe: Unicode NFKC, strip a lead-in such as "The answer is",
lower case, remove punctuation and the articles a/an/the, collapse whitespace; then tests equality. `contains`
accepts a response when the normalised reference appears as whole words inside it. A reference may list several
accepted answers separated by `|` (e.g. `transfer RNA|tRNA`).

**Pitfalls.** `exact` punishes formatting, not knowledge. `contains` gives credit to hedged answers that list
several options ("mitochondrion or nucleus"). Neither handles synonyms you did not list.

**On the demo data.** Four simulated models (true accuracy 0.55 to 0.92) answer 24 cell-biology questions twice, in
nine surface styles. The table compares each rule with the known truth.""",
    input_kind="jsonl", run=_exact_run, demo=S.exact_demo, input_help=RESP_HELP,
    params=[
        Param("mode", "Matching rule", "choice", "normalised",
              "exact: identical strings; normalised: case/punctuation/articles ignored; contains: the reference "
              "appears inside the response.", choices=["exact", "normalised", "contains"]),
        Param("alias_sep", "Alias separator", "str", "|",
              "Character that separates several accepted answers in the reference column. Empty = no aliases."),
    ],
    references=["Rajpurkar P, Zhang J, Lopyrev K, Liang P (2016) SQuAD: 100,000+ questions for machine comprehension "
                "of text. EMNLP 2016:2383-2392."],
    tags=["exact match", "normalisation", "accuracy", "short answer"],
))


# ---- numeric answers with units -------------------------------------------------------------------------------

def _numeric_run(data, rel_tol, abs_tol, which, require_unit):
    df, truth = unpack(data)
    df = need(df, ["item_id", "model", "response", "reference"])
    out = [numeric_match(r, ref, rel_tol / 100, abs_tol, which, require_unit)
           for r, ref in zip(df["response"], df["reference"].astype(str))]
    df["status"] = [o["status"] for o in out]
    df["ratio"] = [o["ratio"] for o in out]
    df["score"] = (df["status"] == "correct").astype(int)
    res = Result(title="Numeric answers with units")
    res.metric("Accuracy", df["score"].mean(), help="Share of responses within tolerance after unit conversion.")
    res.metric("No number found", np.mean(df["status"] == "no number"),
               help="Responses with no parsable number (counted wrong).")
    naive = np.array([normalise(r).replace(" ", "") == normalise(ref).replace(" ", "")
                      for r, ref in zip(df["response"], df["reference"])])
    res.metric("String-match accuracy", naive.mean(), help="What exact string matching would have given.")
    if "correct" in truth:
        res.metric("Agreement with truth", np.mean(df["score"].to_numpy() == truth["correct"]),
                   help="Fraction of responses where the scorer's verdict equals the known truth.")
    rows = [[m, len(g), round(g["score"].mean(), 4), int((g["status"] == "unit mismatch").sum()),
             int((g["status"] == "no number").sum())] for m, g in df.groupby("model", sort=False)]
    cols = ["model", "n", "accuracy", "unit mismatches", "no number"]
    if "accuracy" in truth:
        for r in rows:
            g = (df["model"] == r[0]).to_numpy()
            r += [truth["accuracy"][r[0]], round(truth["correct"][g].mean(), 4)]
        cols += ["true accuracy (sim)", "truth (sample)"]
    res.table("Per model", cols, rows)
    lr = np.log10(np.abs(df["ratio"].to_numpy(float)))
    lr = lr[np.isfinite(lr)]
    if len(lr):
        h, e = np.histogram(np.clip(lr, -4, 4), bins=np.arange(-4.25, 4.5, 0.25))
        res.plot("How far off are the answers?", [{"name": "responses", "x": (e[:-1] + e[1:]) / 2, "y": h,
                                                   "kind": "bar"}],
                 xlabel="log10(answer / reference)", ylabel="responses",
                 caption="0 = right; peaks at +3 or -3 are unit slips (a factor of 1000, e.g. µM vs nM).")
    if "error_type" in truth:
        cross = pd.crosstab(pd.Series(truth["error_type"], name="true"), df["status"].rename("scored"))
        res.table("True error type vs scorer status", ["true type"] + list(cross.columns),
                  [[i] + list(r) for i, r in zip(cross.index, cross.to_numpy())])
    scored_table(res, df, ["status"])
    return res


register(Tool(
    id="numeric_match", title="Numeric answers with units and tolerance", area="Scoring", level="routine",
    summary="Parse the number and unit in each response, convert units (nM/µM/mM, Da/kDa, nm/µm, s/ms ...) and "
            "check it against the reference within a relative or absolute tolerance.",
    help="""**What it does.** Finds the answer quantity in free text, converts it to the reference's unit and marks
it correct when `|pred - ref| <= max(abs_tol, rel_tol x |ref|)`.

**When to use it.** Calculations: unit conversions, kinetics, dilutions, concentrations, masses, lengths, times.

**How it works.** A regular expression reads numbers in plain (`2500`), comma (`2,500`), scientific (`2.5e-6`,
`2.5 x 10^-6`) form with an optional unit. Units come from a small table (concentration M/mM/µM/nM/pM, amount
mol, mass g, molar mass Da/kDa/MDa and g/mol, length m/µm/nm/Å, time s/ms/min/h, volume L/mL/µL, energy J/cal,
frequency Hz/rpm, %, bp/kb) with prefixes and spelling aliases (`uM`, `microns`). Compound units like `µM/s` divide
two table units. When the text has several numbers the one with the reference's dimension is preferred, then the
last (or first) one. A unit of the wrong dimension is "unit mismatch".

**Pitfalls.** Temperatures (°C/K) and log scales (pH) are not converted. A response that restates an input value
after its answer is mis-read with `last`; check the scored-response table. Pick `rel_tol` from how precisely the
question's inputs were given (1% for 3 significant figures).

**On the demo data.** 60 generated problems (conversions, Michaelis-Menten rates, dilutions) answered by three
simulated models (true accuracy 0.60, 0.75, 0.88). Correct answers are written in random equivalent units; wrong
ones are unit slips (x1000), arithmetic errors, or no number. String matching gets almost all of them wrong.""",
    input_kind="jsonl", run=_numeric_run, demo=S.numeric_demo,
    input_help=RESP_HELP + " The reference holds a number with its unit, e.g. `2500 nM` or `3.2 µM/s`.",
    params=[
        Param("rel_tol", "Relative tolerance", "float", 1.0, "Accept answers within this percentage of the "
              "reference value.", 0, 100, 0.1, unit="%"),
        Param("abs_tol", "Absolute tolerance", "float", 0.0, "Also accept answers within this absolute distance "
              "(in the reference's unit). Useful when the reference is zero.", 0, 1e9, 0.01),
        Param("which", "Which number", "choice", "last", "When a response contains several numbers of the right "
              "dimension: the last one (usual for worked answers) or the first.", choices=["last", "first"]),
        Param("require_unit", "Require a unit", "bool", False,
              "Count a bare number as wrong when the reference has a unit (stricter grading)."),
    ],
    references=["Hendrycks D et al. (2021) Measuring mathematical problem solving with the MATH dataset. NeurIPS "
                "Datasets and Benchmarks.",
                "BIPM (2019) The International System of Units (SI), 9th edition."],
    tags=["numeric", "units", "tolerance", "conversion"],
))


# ---- multiple-choice extraction -------------------------------------------------------------------------------

def _mc_run(data, letters, strict):
    df, truth = unpack(data)
    df = need(df, ["item_id", "model", "response", "reference"])
    ex = [extract_choice(r, letters, strict) for r in df["response"]]
    df["choice"] = [e[0] for e in ex]
    df["rule"] = [e[1] for e in ex]
    ref = df["reference"].astype(str).str.strip().str.upper()
    df["score"] = (df["choice"] == ref).astype(int)
    unp = df["choice"].isna().to_numpy()
    res = Result(title="Multiple-choice extraction")
    res.metric("Accuracy", df["score"].mean(), help="Unparseable responses count as wrong.")
    res.metric("Unparseable rate", unp.mean(), help="Responses where no single letter could be read.")
    naive = np.array([first_letter_naive(r, letters) for r in df["response"]], dtype=object)
    res.metric("Naive first-letter accuracy", np.mean(naive == ref.to_numpy()),
               help="Accuracy if you took the first capital letter A-D in the text (a common shortcut).")
    if "choice" in truth:
        tc = np.array([c if isinstance(c, str) else "none" for c in truth["choice"]], dtype=object)
        got = np.array([c if isinstance(c, str) else "none" for c in df["choice"]], dtype=object)
        res.metric("Extraction accuracy", np.mean(tc == got),
                   help="Share of responses where the extracted letter (or 'none') equals the letter the simulated "
                        "model really chose.")
        res.metric("Naive extraction accuracy", np.mean(tc == np.array([c or "none" for c in naive], dtype=object)),
                   help="Same check for the first-capital-letter shortcut.")
        st = np.asarray(truth["style"], dtype=object)
        nv = np.array([c or "none" for c in naive], dtype=object)
        rows = [[s, int((st == s).sum()), round(float(np.mean(tc[st == s] == got[st == s])), 3),
                 round(float(np.mean(tc[st == s] == nv[st == s])), 3)] for s in pd.unique(st)]
        res.table("Extraction accuracy by response style", ["style", "n", "this extractor", "naive"], rows)
    rows = [[m, len(g), round(g["score"].mean(), 4), round(g["choice"].isna().mean(), 4)]
            + [round(float((g["choice"] == L).mean()), 3) for L in letters] for m, g in df.groupby("model", sort=False)]
    res.table("Per model", ["model", "n", "accuracy", "unparseable"] + [f"chose {L}" for L in letters], rows)
    cnt = df["rule"].value_counts()
    res.plot("Which rule read the answer", [{"name": "responses", "x": list(range(len(cnt))), "y": cnt.values,
                                            "kind": "bar"}],
             xlabel=" | ".join(f"{i}: {r}" for i, r in enumerate(cnt.index)), ylabel="responses")
    res.table("Unparseable responses", ["item_id", "model", "response", "rule"],
              df.loc[unp, ["item_id", "model", "response", "rule"]].head(40).to_numpy().tolist())
    scored_table(res, df, ["choice"])
    res.note("Report the unparseable rate with the accuracy: a model that rarely commits to a letter looks worse "
             "under strict parsing. A skewed 'chose X' column can reveal a position preference.")
    return res


register(Tool(
    id="mc_extract", title="Multiple-choice answer extraction", area="Scoring", level="routine",
    summary="Read the chosen option letter from free-text answers with ordered, robust patterns and report the "
            "unparseable rate.",
    help="""**What it does.** Pulls the option letter (A-D by default) out of each free-text response, scores it
against the key and reports how many responses could not be read.

**When to use it.** Multiple-choice science benchmarks where the model answers in prose rather than a single
token.

**How it works.** Patterns are tried from most to least explicit: (1) an explicit statement such as "answer is
(C)", "Answer: C", "the correct option is C" (the last such statement wins), (2) `\\boxed{C}`, (3) bold `**C**`,
(4) a letter at the start ("C. ..."), (5) a bracketed letter "(C)", (6) a bare capital letter. If a rule finds
two different letters the response is ambiguous and counted unparseable rather than guessed. `strict` stops
after rule 3.

**Pitfalls.** The bare-letter rule can read the article "A" in English text; that is why it is tried last and
ambiguity stops it. Lower-case letters are only read inside explicit phrases or brackets. The common shortcut of
taking the first capital A-D is biased towards "A" and "D" (from words like "As" and "DNA").

**On the demo data.** Four simulated models answer 24 questions three times each in nine styles, including
"DNA-level reasoning aside, the correct option is B" and hedges like "could be A or C" (true answer: none).""",
    input_kind="jsonl", run=_mc_run, demo=S.mc_demo,
    input_help=RESP_HELP + " The reference is the key letter (A, B, C, ...).",
    params=[
        Param("letters", "Option letters", "str", "ABCD", "The valid option letters, in order, e.g. ABCDE for "
              "five-option questions."),
        Param("strict", "Strict parsing", "bool", False, "Only accept explicit statements, \\boxed{} or bold "
              "letters; anything else is unparseable."),
    ],
    references=["Hendrycks D et al. (2021) Measuring massive multitask language understanding. ICLR 2021.",
                "Zheng C, Zhou H, Meng F, Zhou J, Huang M (2024) Large language models are not robust multiple "
                "choice selectors. ICLR 2024."],
    tags=["multiple choice", "regex", "parsing", "unparseable"],
))
