"""PII detection and masking.

Two kinds of PII exist in this project:
1. Structured columns (customer_name, customer_email, customer_age, customer_gender).
   These are dropped, hashed or banded before data leaves data/raw/.
2. Free text (issue_description, resolution_notes). These are scanned with the
   patterns below and any hit is replaced with a typed placeholder such as <EMAIL>.
"""
from __future__ import annotations

import hashlib
import os
import re

import pandas as pd

from src.config import CFG

PII_PATTERNS: dict[str, str] = {
    "EMAIL": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "EMAIL_OBFUSCATED": r"[A-Za-z0-9._%+-]+\s+(?:at|\[at\]|\(at\))\s+[A-Za-z0-9-]+(?:\.|\s+dot\s+)[A-Za-z]{2,}",
    "IPV4": r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
    "IPV6": r"\b(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{1,4}\b",
    "PHONE": r"(?<!\w)\+?\d[\d\s().-]{8,}\d(?!\w)",
    "CARD": r"\b(?:\d[ -]?){13,16}\b",
    # value must contain a digit or symbol, so "password is right" is not masked
    "CREDENTIAL": r"(?i)\b(?:password|passwd|pwd|passcode|api[_ -]?key|secret|token|otp)\b\s*(?:[:=]|is)\s*(?=\S*[\d@#$%^&*!_\-])\S{4,}",
    "URL": r"https?://\S+",
}
_COMPILED = {k: re.compile(v) for k, v in PII_PATTERNS.items()}


def scan_text(s: pd.Series) -> pd.DataFrame:
    """Count rows matching each PII pattern. Returns one row per pattern."""
    rows = []
    for name, rx in _COMPILED.items():
        hits = s.str.contains(rx, regex=True, na=False)
        rows.append({"pattern": name, "rows_matched": int(hits.sum()),
                     "share": float(hits.mean())})
    return pd.DataFrame(rows)


def mask_text(text: str, names: set[str] | None = None) -> str:
    """Replace PII in one string with typed placeholders."""
    if not isinstance(text, str):
        return text
    out = text
    for name, rx in _COMPILED.items():
        tag = "EMAIL" if name.startswith("EMAIL") else name
        out = rx.sub(f"<{tag}>", out)
    if names:
        name_rx = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(names))) + r")\b")
        out = name_rx.sub("<NAME>", out)
    return out


def _salt() -> str:
    salt = os.environ.get(CFG["pii_salt_env"])
    if not salt:
        # Development fallback only. Set TICKETS_PII_SALT for anything shared.
        salt = "dev-only-salt-change-me"
    return salt


def normalise_email(e: pd.Series) -> pd.Series:
    """Lower-case and repair 'name at domain.com' style entries before hashing."""
    e = e.astype(str).str.strip().str.lower()
    return e.str.replace(r"\s+(?:at|\[at\]|\(at\))\s+", "@", regex=True)


def hash_id(values: pd.Series, length: int = 16) -> pd.Series:
    """Salted SHA-256 pseudonym. Same input gives the same key, input cannot be read back."""
    salt = _salt()
    uniq = values.unique()
    mapping = {v: hashlib.sha256((salt + str(v)).encode("ascii", "ignore")).hexdigest()[:length]
               for v in uniq}
    return values.map(mapping)


def age_band(age: pd.Series) -> pd.Series:
    bins = [17, 24, 34, 44, 54, 64, 120]
    labels = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    return pd.cut(age, bins=bins, labels=labels)
