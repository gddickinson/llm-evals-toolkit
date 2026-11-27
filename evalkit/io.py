"""Input loaders: bytes (an upload or a file) -> the data a tool's `run` expects, chosen by the tool's `input_kind`.

Kinds:  image  -> 2-D float array (first plane / channel of a TIFF, PNG or JPEG)
        stack  -> 3-D float array (t or z, y, x) from a multi-page TIFF
        volume -> same as stack (z, y, x); tools document the voxel size parameter they need
        table  -> pandas DataFrame from CSV / TSV
        text   -> str (parsed by the tool itself)
        jsonl  -> pandas DataFrame from JSON Lines (one JSON object per line: item_id, model, response, ...);
                  a .csv/.tsv or a JSON array is accepted too, so every evaluation tool takes either format
        none   -> no upload (the tool simulates or uses only parameters)
Projects add kinds here (one function each) and list them in KINDS.
"""
from __future__ import annotations

import io as _io
from pathlib import Path

import numpy as np

MAX_UPLOAD = 200 * 1024 * 1024


def _tiff(data: bytes) -> np.ndarray:
    import tifffile
    return tifffile.imread(_io.BytesIO(data)).astype(np.float32)


def _raster(data: bytes, name: str) -> np.ndarray:
    if name.lower().endswith((".tif", ".tiff")):
        return _tiff(data)
    from PIL import Image
    im = Image.open(_io.BytesIO(data))
    return np.asarray(im.convert("F") if im.mode not in ("I;16", "I") else im, dtype=np.float32)


def load_image(data: bytes, name: str = "") -> np.ndarray:
    a = _raster(data, name)
    while a.ndim > 2:  # first plane; an RGB(A) last axis becomes its first channel
        a = a[..., 0] if a.shape[-1] in (3, 4) and a.ndim == 3 and a.shape[0] > 4 else a[0]
    return a


def load_stack(data: bytes, name: str = "") -> np.ndarray:
    a = _raster(data, name)
    if a.ndim == 2:
        a = a[None]
    while a.ndim > 3:
        a = a[:, 0]
    return a


def load_table(data: bytes, name: str = ""):
    import pandas as pd
    sep = "\t" if name.lower().endswith((".tsv", ".txt")) else ","
    return pd.read_csv(_io.BytesIO(data), sep=sep)


def load_jsonl(data: bytes, name: str = ""):
    """JSON Lines (or a JSON array, or CSV/TSV by extension) -> DataFrame. Blank and `#` comment lines are skipped."""
    import json

    import pandas as pd
    low = name.lower()
    if low.endswith((".csv", ".tsv", ".txt")):
        return load_table(data, name)
    text = data.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise ValueError("empty file")
    if text.startswith("["):
        return pd.DataFrame(json.loads(text))
    rows = []
    for k, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"line {k} is not valid JSON: {e.msg}") from None
    if not rows:
        raise ValueError("no JSON records found")
    return pd.DataFrame(rows)


def load_text(data: bytes, name: str = "") -> str:
    return data.decode("utf-8", errors="replace")


KINDS = {"image": load_image, "stack": load_stack, "volume": load_stack, "table": load_table, "text": load_text,
         "jsonl": load_jsonl}


def load(kind: str, data: bytes, name: str = ""):
    if kind == "none":
        raise ValueError("this tool takes no input file")
    if kind not in KINDS:
        raise ValueError(f"no loader for input kind {kind!r}")
    if len(data) > MAX_UPLOAD:
        raise ValueError("file too large (limit 200 MB)")
    return KINDS[kind](data, name)


def load_path(kind: str, path: str | Path):
    p = Path(path)
    return load(kind, p.read_bytes(), p.name)
