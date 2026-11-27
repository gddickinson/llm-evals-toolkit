"""Numbers with units in free text: a small table of common science units, parsing and tolerance matching.

Each unit maps to (dimension, factor to the base unit). Base units: mol/L, Da, m, s, L, g, Hz, J, mol.
Compound units such as `µM/s` or `nmol/min` are handled as one unit divided by another. Temperature (offset scales)
and log units (pH, dB) are deliberately not converted.
"""
from __future__ import annotations

import math
import re

_PREFIX = {"p": 1e-12, "n": 1e-9, "µ": 1e-6, "u": 1e-6, "m": 1e-3, "": 1.0, "k": 1e3, "M": 1e6}


def _family(dim, base, symbols, prefixes="pnµumk"):
    out = {}
    for sym in symbols:
        out[sym] = (dim, base)
        for p in prefixes:
            out[p + sym] = (dim, base * _PREFIX[p])
    return out


UNITS: dict[str, tuple[str, float]] = {}
UNITS.update(_family("concentration", 1.0, ["M"], "pnµum"))
UNITS.update(_family("amount", 1.0, ["mol"], "pnµumk"))
UNITS.update(_family("mass", 1.0, ["g"], "pnµumk"))
UNITS.update(_family("length", 1.0, ["m"], "pnµumk"))
UNITS.update(_family("volume", 1.0, ["L", "l"], "pnµum"))
UNITS.update(_family("time", 1.0, ["s"], "pnµum"))
UNITS.update(_family("frequency", 1.0, ["Hz"], "kM"))
UNITS.update(_family("energy", 1.0, ["J"], "km"))
UNITS.update({
    "Da": ("molar mass", 1.0), "kDa": ("molar mass", 1e3), "MDa": ("molar mass", 1e6), "g/mol": ("molar mass", 1.0),
    "kg/mol": ("molar mass", 1e3),
    "cm": ("length", 1e-2), "Å": ("length", 1e-10), "A°": ("length", 1e-10), "angstrom": ("length", 1e-10),
    "min": ("time", 60.0), "h": ("time", 3600.0), "hr": ("time", 3600.0), "day": ("time", 86400.0),
    "cal": ("energy", 4.184), "kcal": ("energy", 4184.0),
    "%": ("fraction", 0.01), "fraction": ("fraction", 1.0),
    "rpm": ("frequency", 1 / 60.0), "bp": ("sequence length", 1.0), "kb": ("sequence length", 1e3),
    "Mb": ("sequence length", 1e6),
})
ALIASES = {"uM": "µM", "μM": "µM", "um": "µm", "μm": "µm", "μg": "µg", "ug": "µg", "μL": "µL", "uL": "µL", "ul": "µL",
           "μl": "µL", "μs": "µs", "us": "µs", "μmol": "µmol", "umol": "µmol", "sec": "s", "secs": "s", "seconds": "s",
           "second": "s", "msec": "ms", "minutes": "min", "mins": "min", "minute": "min", "hours": "h", "hour": "h",
           "days": "day", "molar": "M", "daltons": "Da", "dalton": "Da", "kd": "kDa", "kD": "kDa", "kda": "kDa",
           "nanometers": "nm", "nanometres": "nm", "micrometres": "µm", "micrometers": "µm", "microns": "µm",
           "micron": "µm", "liters": "L", "litres": "L", "ml": "mL", "percent": "%"}

_UNIT_CHARS = r"[A-Za-zµμ°%Å/]"
NUM = re.compile(
    r"(?<![\w.])([-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+−]?\.\d+)"
    r"(?:\s*(?:[eE]([-+−]?\d+)|[x×*·]\s*10\s*\^?\s*([-+−]?\d+)))?"
    rf"\s*({_UNIT_CHARS}(?:{_UNIT_CHARS}|\d(?=\b))*)?")


def canon_unit(u: str | None):
    """(dimension, factor) for a unit string, or None if unknown. Handles `a/b` compound units."""
    if not u:
        return None
    u = u.strip().rstrip(".,;)")
    u = ALIASES.get(u, u)
    if u in UNITS:
        return UNITS[u]
    if "/" in u:
        num, _, den = u.partition("/")
        a, b = canon_unit(num), canon_unit(den)
        if a and b:
            return (f"{a[0]}/{b[0]}", a[1] / b[1])
    return None


def _to_float(s: str) -> float:
    return float(s.replace(",", "").replace("−", "-"))


def parse_quantities(text) -> list[tuple[float, str | None, tuple | None]]:
    """All (value, unit string, (dimension, factor) or None) found in the text, in order."""
    out = []
    for m in NUM.finditer("" if text is None else str(text)):
        v = _to_float(m.group(1))
        exp = m.group(2) or m.group(3)
        if exp:
            v *= 10 ** _to_float(exp)
        unit = m.group(4)
        cu = canon_unit(unit)
        if unit and cu is None:  # a word after the number ("5 enzymes") is not a unit
            unit = None
        out.append((v, unit, cu))
    return out


def pick_quantity(text, which="last", want_dim=None):
    """The answer quantity: prefer quantities whose dimension matches `want_dim`; then first/last by `which`."""
    qs = parse_quantities(text)
    if want_dim:
        same = [q for q in qs if q[2] and q[2][0] == want_dim]
        qs = same or qs
    if not qs:
        return None
    return qs[-1] if which == "last" else qs[0]


def numeric_match(response, reference, rel_tol=0.01, abs_tol=0.0, which="last", require_unit=False):
    """Compare the response's answer quantity with the reference (e.g. '2.5 µM'), converting units.

    Returns dict: status (correct | wrong | unit mismatch | no number | missing unit), predicted value in the
    reference's unit, and the ratio pred/ref. Correct when |pred - ref| <= max(abs_tol, rel_tol * |ref|)."""
    refq = pick_quantity(reference, "first")
    if refq is None:
        raise ValueError(f"reference {reference!r} has no number")
    rv, _, rdim = refq
    q = pick_quantity(response, which, rdim[0] if rdim else None)
    if q is None:
        return {"status": "no number", "pred": math.nan, "ratio": math.nan}
    v, unit, dim = q
    if rdim and dim:
        if dim[0] != rdim[0]:
            return {"status": "unit mismatch", "pred": math.nan, "ratio": math.nan}
        v = v * dim[1] / rdim[1]
    elif rdim and not dim and require_unit:
        return {"status": "missing unit", "pred": v, "ratio": v / rv if rv else math.nan}
    ok = abs(v - rv) <= max(abs_tol, rel_tol * abs(rv))
    return {"status": "correct" if ok else "wrong", "pred": v, "ratio": v / rv if rv else math.nan}
