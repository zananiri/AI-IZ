"""Small shared helpers: logging, Windows long paths, hashing, text normalisation."""

from __future__ import annotations

import hashlib
import os
import re
import sys
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path

_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _T0:7.1f}s] {msg}", file=sys.stderr, flush=True)


def long_path(p: Path | str) -> str:
    """Windows paths over 260 chars (common in this archive) need the \\\\?\\ prefix."""
    s = os.path.abspath(str(p))
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


@contextmanager
def exclusive_lock(path: Path):
    """Hold an OS lock on `path` for the duration, or raise BlockingIOError if another process holds
    it. The OS drops the lock when the holder exits, even if it is killed, so nothing goes stale."""
    f = open(path, "a+b")  # noqa: SIM115 -- closed in the finally below
    f.seek(0)                # every process locks the same byte: the first one
    try:
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as e:
                raise BlockingIOError(str(e)) from e
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        f.close()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(long_path(p), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel_posix(p: Path, root: Path) -> str:
    return p.relative_to(root).as_posix()


def clean_text(t: str) -> str:
    t = unicodedata.normalize("NFC", t or "")
    t = t.replace(" ", " ").replace("‏", "").replace("‎", "").replace("﻿", "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


_AR_DIACRITICS = re.compile(r"[ً-ْٰـ]")   # harakat, dagger alef, tatweel


def normalize_for_search(t: str) -> str:
    """Lower-case, and fold Arabic letter variants so OCR spellings match: أ/إ/آ->ا, ة->ه, ى->ي."""
    t = _AR_DIACRITICS.sub("", t.lower())
    return t.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"}))


def script_mix(t: str) -> dict[str, float]:
    counts = {"ar": 0, "he": 0, "lat": 0}
    for ch in t:
        o = ord(ch)
        if 0x0600 <= o <= 0x06FF or 0xFB50 <= o <= 0xFEFF:
            counts["ar"] += 1
        elif 0x0590 <= o <= 0x05FF:
            counts["he"] += 1
        elif ch.isalpha() and o < 0x250:
            counts["lat"] += 1
    total = sum(counts.values()) or 1
    return {k: v / total for k, v in counts.items()}


def detect_language(t: str) -> str:
    """ar | he | en | fr | de | it | es | mixed | unknown — by script first, langdetect for Latin text."""
    sample = t[:4000]
    mix = script_mix(sample)
    letters = sum(1 for ch in sample if ch.isalpha())
    if letters < 40:
        return "unknown"
    if mix["ar"] > 0.5:
        return "ar"
    if mix["he"] > 0.5:
        return "he"
    if mix["ar"] > 0.2 or mix["he"] > 0.2:
        return "mixed"
    try:
        from langdetect import DetectorFactory, detect

        DetectorFactory.seed = 0
        lang = detect(sample)
        return lang if lang in {"en", "fr", "de", "it", "es"} else "en"
    except Exception:
        return "en"
