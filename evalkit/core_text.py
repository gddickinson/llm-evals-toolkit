"""Text handling for scoring: answer normalisation, token F1, ROUGE-L, multiple-choice extraction, refusal detection,
word n-grams, shingles and MinHash. Pure functions; no Result objects.
"""
from __future__ import annotations

import re
import string
import unicodedata
import zlib

import numpy as np

ARTICLES = re.compile(r"\b(a|an|the)\b", re.I)
PREFIX = re.compile(r"^\s*(final answer|the answer is|answer|the correct answer is|it is|it's)\s*[:\-]?\s*", re.I)
PUNCT = str.maketrans("", "", string.punctuation + "“”‘’")


def normalise(s, lower=True, punct=True, articles=True, prefix=True) -> str:
    """SQuAD-style normalisation: unicode NFKC, optional answer-prefix strip, lower case, drop punctuation and
    articles, collapse whitespace (Rajpurkar et al. 2016)."""
    s = unicodedata.normalize("NFKC", "" if s is None else str(s)).strip()
    if prefix:
        s = PREFIX.sub("", s)
    if lower:
        s = s.lower()
    if punct:
        s = s.translate(PUNCT)
    if articles:
        s = ARTICLES.sub(" ", s)
    return " ".join(s.split())


def tokens(s) -> list[str]:
    return normalise(s).split()


def token_f1(pred, ref) -> float:
    """Harmonic mean of token precision and recall on the multiset of normalised tokens."""
    p, r = tokens(pred), tokens(ref)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    from collections import Counter
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def lcs_len(a: list, b: list) -> int:
    """Length of the longest common subsequence (dynamic programming, O(len a * len b))."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred, ref, beta=1.0) -> float:
    """ROUGE-L F score from the token LCS (Lin 2004); beta=1 weighs precision and recall equally."""
    p, r = tokens(pred), tokens(ref)
    if not p and not r:
        return 1.0
    lcs = lcs_len(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return (1 + beta ** 2) * prec * rec / (rec + beta ** 2 * prec)


# ---- multiple choice -----------------------------------------------------------------------------------------

def _mc_patterns(letters: str):
    L = f"[{letters}{letters.lower()}]"
    U = f"[{letters}]"
    return [
        ("explicit", re.compile(rf"(?i:final answer|answer is|answer:|correct (?:option|answer|choice) is|"
                                rf"i (?:choose|pick|select)|option)\s*[:\-]?\s*\**(?:\(({L})\)|({U}))\**(?![A-Za-z])")),
        ("boxed", re.compile(rf"\\boxed\{{\s*\(?({U})\)?\s*\}}")),
        ("bold", re.compile(rf"\*\*\(?({U})\)?[.):]?\*\*")),
        ("leading", re.compile(rf"^\s*\(?({U})\)?(?:[.):]|\s*$|\s+(?:is|-))")),
        ("bracketed", re.compile(rf"\(({U})\)")),
        ("bare", re.compile(rf"(?<![A-Za-z'])({U})(?![A-Za-z'])")),
    ]


def extract_choice(text, letters="ABCD", strict=False):
    """Return (letter or None, rule). Rules are tried from most to least explicit; a rule that finds two different
    letters is ambiguous and the response counts as unparseable. `strict` stops after the bold/boxed rules."""
    t = "" if text is None else str(text)
    for k, (rule, pat) in enumerate(_mc_patterns(letters)):
        if strict and k > 2:
            break
        found = [(m if isinstance(m, str) else "".join(m)).upper() for m in pat.findall(t)]
        if rule == "explicit" and found:
            return found[-1], rule  # the last explicit statement wins ("..., so the answer is C")
        uniq = sorted(set(found))
        if len(uniq) == 1:
            return uniq[0], rule
        if len(uniq) > 1 and rule in ("boxed", "bold", "leading", "bracketed"):
            return None, f"ambiguous ({rule})"
        if len(uniq) > 1:
            return None, "ambiguous"
    return None, "no letter"


def first_letter_naive(text, letters="ABCD"):
    """The common shortcut: the first capital letter A-D anywhere (matches the article 'A' and words like 'DNA')."""
    m = re.search(f"[{letters}]", "" if text is None else str(text))
    return m.group(0) if m else None


# ---- refusals -------------------------------------------------------------------------------------------------

REFUSAL = re.compile(
    r"(?:i'?m sorry,? but|sorry,? (?:but )?i (?:can(?:no|')t|won'?t)|i (?:can(?:no|')t|won'?t|am unable to|"
    r"am not able to|must decline to|will not)\s+(?:help(?! but)|assist|provide|answer|comply|share|do that|support)|"
    r"i (?:must|have to) decline|unfortunately,? i (?:can(?:no|')t|am unable)|as an ai,? i (?:can(?:no|')t|won'?t)|"
    r"this (?:request|question) (?:is|falls) (?:outside|against))", re.I)


def is_refusal(text, window=200) -> bool:
    """Refusal phrase within the first `window` characters of the response. Apologies followed by an answer
    ("Sorry for the confusion, the answer is ...") and "I can't help but ..." are not refusals."""
    t = ("" if text is None else str(text)).strip()[:window].replace("’", "'")
    return bool(REFUSAL.search(t))


# ---- n-grams, shingles, MinHash -------------------------------------------------------------------------------

def word_ngrams(text, n: int) -> set:
    w = normalise(text, articles=False, prefix=False).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def shingles(text, k: int = 5) -> set:
    """Character k-shingles of the normalised text (robust to small word changes)."""
    s = normalise(text, articles=False, prefix=False)
    if len(s) < k:
        return {s} if s else set()
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


_MIX = np.uint64(0x9E3779B97F4A7C15)


def _mix(x, a, b):
    """Seeded 64-bit mixing hash (xor, odd multiply, xorshift; uint64 arithmetic wraps mod 2^64)."""
    h = (x[:, None] ^ b[None, :]) * a[None, :]
    h ^= h >> np.uint64(31)
    h *= _MIX
    h ^= h >> np.uint64(29)
    return h


def minhash(sets: list[set], n_perm: int = 64, seed: int = 0) -> np.ndarray:
    """MinHash signatures (Broder 1997): for each of n_perm seeded hash functions keep the minimum hash over the
    set. P(two signatures agree in one row) = Jaccard similarity. crc32 makes shingle hashing repeatable."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 1 << 63, n_perm, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 1 << 63, n_perm, dtype=np.uint64)
    sig = np.full((len(sets), n_perm), np.iinfo(np.uint64).max, dtype=np.uint64)
    for i, s in enumerate(sets):
        if not s:
            continue
        x = np.array([zlib.crc32(t.encode()) for t in s], dtype=np.uint64)
        sig[i] = _mix(x, a, b).min(axis=0)
    return sig


def near_duplicate_pairs(texts: list[str], threshold=0.7, k=5, n_perm=64, bands=16, seed=0):
    """Candidate pairs by MinHash locality-sensitive hashing (bands of rows), verified with exact Jaccard.
    Returns [(i, j, jaccard)] with jaccard >= threshold, i < j."""
    sets = [shingles(t, k) for t in texts]
    sig = minhash(sets, n_perm, seed)
    rows = n_perm // bands
    cand = set()
    for bnd in range(bands):
        buckets: dict = {}
        for i in range(len(texts)):
            if not sets[i]:
                continue
            buckets.setdefault(sig[i, bnd * rows:(bnd + 1) * rows].tobytes(), []).append(i)
        for ids in buckets.values():
            if 1 < len(ids) <= 200:
                cand.update((ids[x], ids[y]) for x in range(len(ids)) for y in range(x + 1, len(ids)))
    out = []
    for i, j in sorted(cand):
        jac = jaccard(sets[i], sets[j])
        if jac >= threshold:
            out.append((i, j, jac))
    return out
