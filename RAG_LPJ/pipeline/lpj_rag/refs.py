"""Project references, dates and money amounts, normalised.

ACN references appear as 23/00116, 23_00064, 23 00061, 23-00065, 25.00374, 23 000274 and 2400125;
they all normalise to "YY/NNNNN". LPJ grant numbers (GA 369 22) normalise to "GA 369/22".
"""

from __future__ import annotations

import re
from datetime import date

_ACN_BARE = re.compile(r"(?<![\d.,/])(1[0-9]|2[0-9])[ _/.\-]?(0{1,2}\d{3,4})(?![\d,]|\.\d)")
# In running text a bare 7-digit number is too ambiguous, so require a lead-in word.
_ACN_TEXT = re.compile(
    r"(?:\bLAT|\bNATIONAL|\bNAT|\bINTERDIOCESAN|\bproject(?:\s+(?:code|no\.?|number|nr\.?))?|\bACN|\bcode|\bref\.?|"
    r"\bProjekt(?:nummer)?|\bprojet)\s*[:#.\-]?\s*(1[0-9]|2[0-9])[ _/.\-]?(0{1,2}\d{3,4})(?!\d)", re.I)
_GA = re.compile(r"\bGA[ _\-]?(\d{3,4})[ _/\-](\d{2})\b", re.I)


def _acn(yy: str, num: str) -> str:
    return f"{yy}/{int(num):05d}"


def refs_in_path(segment: str) -> tuple[list[str], list[str]]:
    ga = [f"GA {int(a)}/{b}" for a, b in _GA.findall(segment)]
    stripped = _GA.sub(" ", segment)
    acn = [_acn(a, b) for a, b in _ACN_BARE.findall(stripped)]
    return list(dict.fromkeys(acn)), list(dict.fromkeys(ga))


def refs_in_text(text: str) -> tuple[list[str], list[str]]:
    ga = [f"GA {int(a)}/{b}" for a, b in _GA.findall(text)]
    acn = [_acn(a, b) for a, b in _ACN_TEXT.findall(text)]
    # "23/00116" written with a slash is distinctive enough without a lead-in
    acn += [_acn(a, b) for a, b in re.findall(r"(?<![\d/])(1[0-9]|2[0-9])/(0\d{4})(?!\d)", text)]
    return list(dict.fromkeys(acn)), list(dict.fromkeys(ga))


def ref_tokens(acn: list[str], ga: list[str]) -> str:
    """Single tokens for the full-text index: acn2300116 ga369_22, plus the bare forms people type."""
    toks = []
    for r in acn:
        yy, n = r.split("/")
        toks += [f"acn{yy}{n}", f"{yy}{n}", n]
    for r in ga:
        num, yy = r[3:].split("/")
        toks += [f"ga{num}_{yy}", f"ga{num}"]
    return " ".join(dict.fromkeys(toks))


def query_ref_tokens(q: str) -> list[str]:
    acn, ga = refs_in_path(q)
    acn2, ga2 = refs_in_text(q)
    toks = []
    for r in dict.fromkeys(acn + acn2):
        yy, n = r.split("/")
        toks.append(f"acn{yy}{n}")
    for r in dict.fromkeys(ga + ga2):
        num, yy = r[3:].split("/")
        toks.append(f"ga{num}_{yy}")
    return toks


# ---------------------------------------------------------------- dates

_MONTHS = {
    "jan": 1, "january": 1, "janvier": 1, "gennaio": 1, "feb": 2, "february": 2, "février": 2, "fevrier": 2,
    "febbraio": 2, "mar": 3, "march": 3, "mars": 3, "marzo": 3, "apr": 4, "april": 4, "avril": 4, "aprile": 4,
    "may": 5, "mai": 5, "maggio": 5, "jun": 6, "june": 6, "juin": 6, "giugno": 6, "jul": 7, "july": 7,
    "juillet": 7, "luglio": 7, "aug": 8, "august": 8, "août": 8, "aout": 8, "agosto": 8, "sep": 9, "sept": 9,
    "september": 9, "septembre": 9, "settembre": 9, "oct": 10, "october": 10, "octobre": 10, "ottobre": 10,
    "nov": 11, "november": 11, "novembre": 11, "dec": 12, "december": 12, "décembre": 12, "decembre": 12,
    "dicembre": 12,
}
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_D_NUM = re.compile(r"(?<!\d)(\d{1,2})[./\-](\d{1,2})[./\-](20\d{2})(?!\d)")
_D_ISO = re.compile(r"(?<!\d)(20\d{2})[./\-](\d{1,2})[./\-](\d{1,2})(?!\d)")
_D_MDY = re.compile(rf"\b({_MON})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d{{2}})\b", re.I)
_D_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th|er)?\s+({_MON})\.?,?\s+(20\d{{2}})\b", re.I)


def _mk(y: int, m: int, d: int, lo: int, hi: int) -> date | None:
    try:
        out = date(y, m, d)
    except ValueError:
        return None
    return out if lo <= y <= hi else None


def find_date(text: str, lo: int = 2010, hi: int = 2027) -> date | None:
    """The first plausible date in the text. Numeric dates are read day-first (local and ACN usage)."""
    best: tuple[int, date] | None = None

    def offer(pos: int, d: date | None):
        nonlocal best
        if d and (best is None or pos < best[0]):
            best = (pos, d)

    for m in _D_NUM.finditer(text):
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        offer(m.start(), _mk(y, b, a, lo, hi) or _mk(y, a, b, lo, hi))
    for m in _D_ISO.finditer(text):
        offer(m.start(), _mk(int(m[1]), int(m[2]), int(m[3]), lo, hi))
    for m in _D_MDY.finditer(text):
        offer(m.start(), _mk(int(m[3]), _MONTHS[m[1].lower()], int(m[2]), lo, hi))
    for m in _D_DMY.finditer(text):
        offer(m.start(), _mk(int(m[3]), _MONTHS[m[2].lower()], int(m[1]), lo, hi))
    return best[1] if best else None


# ---------------------------------------------------------------- money

CURRENCIES = {
    "EUR": r"€|\beur\b|\beuros?\b|\byuro\b|يورو",
    "JOD": r"\bjod\b|\bjd\b|دينار|\bdinars?\b",
    "ILS": r"₪|\bils\b|\bnis\b|شيكل|شيقل|\bshekels?\b",
    "USD": r"\busd\b|\$|دولار|\bdollars?\b",
}


def detect_currency(text: str) -> str | None:
    counts = {c: len(re.findall(p, text, re.I)) for c, p in CURRENCIES.items()}
    cur, n = max(counts.items(), key=lambda kv: kv[1])
    return cur if n else None


def parse_amount(s: str) -> float | None:
    """1,234.56 | 1.234,56 | 1 234 | 20.000 -> float."""
    s = s.strip().replace(" ", "").replace(" ", "").replace("'", "")
    if not re.search(r"\d", s):
        return None
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = s.replace(",", "") if len(tail) == 3 else head.replace(",", "") + "." + tail
    elif s.count(".") > 1 or (s.count(".") == 1 and len(s.rpartition(".")[2]) == 3 and len(s) > 4):
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


_NUM = r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?"
_TOTAL_LINE = re.compile(r"grand total|total amount|net total|\btotal\b|المجموع|الإجمالي|الاجمالي|المبلغ|montant total|totale", re.I)


def total_amount(text: str) -> float | None:
    """Largest number on a 'total' line: good enough to tag invoices/receipts; not an audit figure."""
    best = None
    for line in text.splitlines():
        if _TOTAL_LINE.search(line):
            for raw in re.findall(_NUM, line):
                v = parse_amount(raw)
                if v is not None and 0 < v < 5_000_000 and not (2010 <= v <= 2030 and "." not in raw and "," not in raw):
                    best = v if best is None else max(best, v)
    return best


_GRANT = re.compile(
    rf"(?:€|EUR|euros?)\s*({_NUM})|({_NUM})\s*(?:€|EUR|euros?)\b", re.I)
_GRANT_CTX = re.compile(r"grant|approv|amount|contribution|subsid|sum of|montant|subvention|allocated|decided", re.I)


def grant_amount(text: str) -> float | None:
    """The first euro amount mentioned near grant/approval wording (ACN letters, agreements, acknowledgements)."""
    for m in _GRANT.finditer(text):
        window = text[max(0, m.start() - 250): m.end() + 80]
        if _GRANT_CTX.search(window):
            v = parse_amount(m[1] or m[2])
            if v and 50 <= v <= 2_000_000:
                return v
    return None
