"""Helpers every tool uses to accept its input: a DataFrame (uploaded JSONL/CSV) or a demo dict with ground truth.

- `unpack(data)`          -> (DataFrame, truth dict or {})
- `need(df, names)`       -> rename case-insensitive aliases to canonical column names, error if any is missing
- `as01(series)`          -> 0/1 floats from booleans, 0/1, "true"/"yes"/"correct" ...
- `pick_models(df, a, b)` -> the two model names to compare (first two by default)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ALIASES = {
    "item_id": ["item_id", "item", "id", "question_id", "qid", "problem_id", "task_id"],
    "model": ["model", "system", "model_name"],
    "response": ["response", "output", "completion", "answer_text", "prediction", "pred"],
    "reference": ["reference", "gold", "target", "answer", "expected", "ref"],
    "correct": ["correct", "is_correct", "score01", "label_correct", "pass", "passed"],
    "confidence": ["confidence", "conf", "prob", "probability", "p_correct"],
}

TRUE_WORDS = {"1", "true", "yes", "y", "correct", "pass", "passed", "t"}
FALSE_WORDS = {"0", "false", "no", "n", "incorrect", "fail", "failed", "f", "wrong"}


def unpack(data):
    """Return (DataFrame, truth). Demo inputs are {"df": DataFrame, "truth": {...}}; uploads are a DataFrame."""
    if isinstance(data, dict) and "df" in data:
        return data["df"].copy(), dict(data.get("truth", {}))
    if isinstance(data, pd.DataFrame):
        return data.copy(), {}
    if isinstance(data, list):
        return pd.DataFrame(data), {}
    raise ValueError("expected a table of records (JSONL or CSV)")


def need(df: pd.DataFrame, names, optional=()) -> pd.DataFrame:
    """Rename known aliases (case-insensitive) to canonical names; raise ValueError naming any missing column."""
    if df is None or len(df) == 0:
        raise ValueError("the input has no rows")
    lower = {str(c).strip().lower(): c for c in df.columns}
    ren = {}
    for name in list(names) + list(optional):
        if name in df.columns:
            continue
        for alias in ALIASES.get(name, [name]):
            if alias in lower and lower[alias] not in ren and lower[alias] not in names:
                ren[lower[alias]] = name
                break
    df = df.rename(columns=ren)
    missing = [n for n in names if n not in df.columns]
    if missing:
        raise ValueError(f"missing column(s) {missing}; found {list(df.columns)}")
    return df


def as01(s: pd.Series) -> np.ndarray:
    """Booleans / numbers / yes-no words -> float array of 0 and 1 (numbers in [0, 1] kept as partial credit)."""
    out = np.empty(len(s), float)
    for i, v in enumerate(s.tolist()):
        if isinstance(v, (bool, np.bool_)):
            out[i] = float(v)
        elif isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v):
            out[i] = float(v)
        else:
            w = str(v).strip().lower()
            if w in TRUE_WORDS:
                out[i] = 1.0
            elif w in FALSE_WORDS:
                out[i] = 0.0
            else:
                try:
                    out[i] = float(w)
                except ValueError:
                    raise ValueError(f"cannot read {v!r} as correct/incorrect") from None
    if np.any((out < 0) | (out > 1)):
        raise ValueError("correctness values must lie between 0 and 1")
    return out


def pick_models(df: pd.DataFrame, a: str = "", b: str = "") -> tuple[str, str]:
    models = [str(m) for m in pd.unique(df["model"].astype(str))]
    if len(models) < 2:
        raise ValueError("need at least two models to compare")
    a = a or models[0]
    b = b or next(m for m in models if m != a)
    for m in (a, b):
        if m not in models:
            raise ValueError(f"model {m!r} not in the data; models: {models}")
    if a == b:
        raise ValueError("choose two different models")
    return a, b


def wide_correct(df: pd.DataFrame, value: str = "correct") -> pd.DataFrame:
    """item x model matrix of a 0/1 column (mean if an item appears twice for a model)."""
    d = df.assign(_v=as01(df[value]), model=df["model"].astype(str), item_id=df["item_id"].astype(str))
    return d.pivot_table(index="item_id", columns="model", values="_v", aggfunc="mean")
