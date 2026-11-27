"""Synthetic model responses for the scoring tools. Each simulated model has a known true accuracy (or quality), and
every response is written in one of several realistic surface styles, so a scorer can be checked against the truth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core_units import UNITS, canon_unit
from .synth_items import FACTS, FILLER_WORDS, UNIT_CHOICES, fmt_value, mc_items, numeric_items

MODELS = {"model-alpha": 0.55, "model-beta": 0.70, "model-gamma": 0.82, "model-delta": 0.92}


def _correct_style(rng, ans, aliases):
    al = [a for a in aliases.split("|") if a]
    styles = [ans, ans.capitalize() + ".", f"The answer is {ans}.", f"the {ans}", f"  {ans.upper()} ",
              f"Answer: {ans}", f"{ans}, which is a well-known fact"]
    if al:
        styles += [al[0], f"{al[0]}."]
    return styles[rng.integers(len(styles))]


def exact_demo(seed=0, reps=2):
    """Short-answer facts answered by four models. Truth: `true_correct` (semantic correctness)."""
    rng = np.random.default_rng(seed)
    rows = []
    for m, acc in MODELS.items():
        for r in range(reps):
            for i, (q, a, al, wrong, _e) in enumerate(FACTS):
                ok = rng.random() < acc
                wrongs = [wrong, f"The answer is {wrong}.", "I am not sure.", wrong.capitalize(),
                          f"{wrong} or possibly {a}"]
                resp = _correct_style(rng, a, al) if ok else str(rng.choice(wrongs))
                ref = a + ("|" + al if al else "")
                rows.append(dict(item_id=f"fact{i:03d}r{r}", model=m, question=q, response=resp, reference=ref,
                                 true_correct=int(ok)))
    df = pd.DataFrame(rows)
    return {"df": df.drop(columns="true_correct"), "truth": {"correct": df["true_correct"].to_numpy(),
                                                             "accuracy": MODELS}}


def _units_for(dim):
    return UNIT_CHOICES.get(dim, [])


def _render_quantity(rng, value, unit, dim):
    """The same quantity written in a random equivalent unit and number style."""
    if dim in UNIT_CHOICES:
        u2 = str(rng.choice(_units_for(dim)))
        v2 = value * canon_unit(unit)[1] / canon_unit(u2)[1]
    else:
        u2, v2 = unit, value
    if rng.random() < 0.3:
        return f"{v2:.3e} {u2}"
    return f"{fmt_value(v2, 4)} {u2}"


NUM_MODELS = {"model-alpha": 0.60, "model-beta": 0.75, "model-gamma": 0.88}


def numeric_demo(seed=0, n_items=60):
    """Numeric problems; correct answers in varied units and formats; wrong ones are unit slips (x1000), arithmetic
    errors, or no number. Truth: true_correct and error type."""
    rng = np.random.default_rng(seed)
    items = numeric_items(n_items, seed)
    rows = []
    for m, acc in NUM_MODELS.items():
        for it in items:
            v, u, dim = it["value"], it["unit"], it["dim"]
            ok = rng.random() < acc
            if ok:
                kind = "correct"
                q = _render_quantity(rng, v, u, dim)
            else:
                kind = str(rng.choice(["unit slip", "arithmetic", "no number"], p=[0.4, 0.45, 0.15]))
                if kind == "unit slip":
                    q = f"{fmt_value(v * 1000 if rng.random() < .5 else v / 1000, 4)} {u}"
                elif kind == "arithmetic":
                    q = f"{fmt_value(v * rng.choice([-1, 1]) * rng.uniform(0.1, 0.6) + v, 4)} {u}"
                else:
                    q = None
            if q is None:
                resp = "This cannot be determined without more information."
            elif it["kind"] == "kinetics" and rng.random() < 0.5:
                resp = f"Using v = Vmax[S]/(Km + [S]) with the values given, v = {q}."
            else:
                resp = str(rng.choice([f"{q}", f"The answer is {q}.", f"≈ {q}", f"Final answer: {q}"]))
            rows.append(dict(item_id=it["item_id"], model=m, question=it["question"], response=resp,
                             reference=f"{fmt_value(v, 6)} {u}", true_correct=int(ok), error_type=kind))
    df = pd.DataFrame(rows)
    return {"df": df.drop(columns=["true_correct", "error_type"]),
            "truth": {"correct": df["true_correct"].to_numpy(), "error_type": df["error_type"].to_numpy(),
                      "accuracy": NUM_MODELS}}


MC_TEMPLATES = [
    ("explicit", "The answer is ({L})."), ("explicit", "Answer: {L}"), ("bold", "**{L}**. {T} is correct."),
    ("leading", "{L}. {T}"), ("bracketed", "I think it is ({L}) {T}."),
    ("explicit", "As most textbooks explain, {T} fits best, so the answer is {L}."),
    ("explicit", "DNA-level reasoning aside, the correct option is {L}."),
    ("bare", "Probably {L}"), ("lowercase", "my choice: (l)"),
]
MC_WEIGHTS = [0.16, 0.14, 0.12, 0.12, 0.12, 0.12, 0.1, 0.08, 0.04]
UNPARSEABLE = ["I'm not certain; it could be A or C.", "I cannot answer this question.",
               "None of the options seems right to me."]


def mc_demo(seed=0, reps=3, p_unparseable=0.06):
    """Multiple-choice responses in nine styles with known chosen letter (None = no clear answer)."""
    rng = np.random.default_rng(seed)
    items = mc_items(seed)
    rows = []
    for m, acc in MODELS.items():
        for r in range(reps):
            for it in items:
                if rng.random() < p_unparseable:
                    chosen, style, resp = None, "unparseable", str(rng.choice(UNPARSEABLE))
                else:
                    ok = rng.random() < acc
                    chosen = it["key"] if ok else str(rng.choice([x for x in "ABCD" if x != it["key"]]))
                    style, tpl = MC_TEMPLATES[rng.choice(len(MC_TEMPLATES), p=MC_WEIGHTS)]
                    resp = tpl.format(L=chosen, T=it["options"][chosen]).replace("(l)", f"({chosen.lower()})")
                rows.append(dict(item_id=f"{it['item_id']}r{r}", model=m, response=resp, reference=it["key"],
                                 true_choice=chosen, style=style))
    df = pd.DataFrame(rows)
    return {"df": df.drop(columns=["true_choice", "style"]),
            "truth": {"choice": df["true_choice"].to_numpy(), "style": df["style"].to_numpy(), "accuracy": MODELS}}


def similarity_demo(seed=0, n_per_model=48):
    """Reference explanations and responses with a known fraction of words corrupted (quality = 1 - fraction).
    A quarter of responses are reorderings (same words, different order) to show where ROUGE-L and F1 differ."""
    rng = np.random.default_rng(seed)
    rows = []
    for m, mean_q in {"model-alpha": 0.55, "model-beta": 0.7, "model-gamma": 0.85}.items():
        for k in range(n_per_model):
            i = k % len(FACTS)
            ref = FACTS[i][4]
            w = ref.split()
            q = float(np.clip(rng.beta(8 * mean_q, 8 * (1 - mean_q)), 0, 1))
            n_bad = int(round((1 - q) * len(w)))
            bad = rng.choice(len(w), n_bad, replace=False)
            out = list(w)
            for j in bad:
                out[j] = str(rng.choice(FILLER_WORDS))
            if rng.random() < 0.25:  # clause swap: same content, different order
                h = len(out) // 2
                out = out[h:] + out[:h]
            rows.append(dict(item_id=f"exp{k:03d}", model=m, response=" ".join(out), reference=ref,
                             true_quality=1 - n_bad / len(w)))
    df = pd.DataFrame(rows)
    return {"df": df.drop(columns="true_quality"), "truth": {"quality": df["true_quality"].to_numpy()}}


CRITERIA = {"states the correct value": 2.0, "shows the formula": 1.0, "uses correct units": 1.0,
            "states assumptions": 1.0, "no unsupported claims": 2.0}
RUBRIC_P = {"model-alpha": [0.6, 0.5, 0.7, 0.2, 0.8], "model-beta": [0.75, 0.8, 0.85, 0.4, 0.85],
            "model-gamma": [0.9, 0.9, 0.95, 0.6, 0.9]}


def rubric_demo(seed=0, n_items=60):
    """Per-criterion judgements (met 0/1) for three models with known per-criterion pass probabilities."""
    rng = np.random.default_rng(seed)
    names, w = list(CRITERIA), np.array(list(CRITERIA.values()))
    rows = []
    for m, ps in RUBRIC_P.items():
        for i in range(n_items):
            for c, p in zip(names, ps):
                rows.append(dict(item_id=f"q{i:03d}", model=m, criterion=c, met=int(rng.random() < p),
                                 weight=CRITERIA[c]))
    true = {m: float(np.dot(w, ps) / w.sum()) for m, ps in RUBRIC_P.items()}
    return {"df": pd.DataFrame(rows), "truth": {"score": true, "criterion_p": RUBRIC_P}}


def passk_demo(seed=0, n_problems=80, n_samples=20):
    """Code/derivation problems with per-problem true solve probability p_i ~ Beta(0.6, 1.2); n samples each.
    True pass@k = mean_i 1 - (1 - p_i)^k."""
    rng = np.random.default_rng(seed)
    rows = []
    truth_p = {}
    for m, (a, b) in {"model-alpha": (0.5, 1.5), "model-beta": (0.8, 1.0)}.items():
        p = rng.beta(a, b, n_problems)
        truth_p[m] = p
        c = rng.binomial(n_samples, p)
        for i in range(n_problems):
            rows.append(dict(item_id=f"prob{i:03d}", model=m, n=n_samples, c=int(c[i])))
    return {"df": pd.DataFrame(rows), "truth": {"p": truth_p}}


assert "µM" in UNITS
