"""Reusable text preprocessing pipeline (Week 2).

The cleaner runs these steps in order. Every step is counted, so each cleaning
decision leaves a record (see clean_series and docs/week2/cleaning_log.md).

    1. ascii        Unicode -> plain ASCII (accents removed, smart quotes replaced)
    2. pii          PII replaced by typed placeholders: <EMAIL>, <IPV4>, <PHONE>, ...
    3. signature    trailing sign-off with a name ("Regards, Priya", "Sent from my iPhone")
    4. lowercase    lower-case everything except the placeholders
    5. greeting     leading greeting ("hello,", "hi team,", "dear support,")
    6. opener       stock opener ("quick question -", "hoping you can help:")
    7. product      in-text product mention ("(on the mobile app)"); product is a separate field
    8. closer       stock closing line ("please advise.", "thanks in advance.")
    9. whitespace   collapse spaces, trim edge punctuation

Usage
    from src.preprocess import TextCleaner, clean_series
    cleaner = TextCleaner()              # scikit-learn compatible transformer
    clean = cleaner.transform(texts)     # list/Series of str -> list of str
    clean, log = clean_series(series)    # cleaned Series + per-step row counts
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.pii import mask_text
from src.text_utils import CLOSERS, GREETING, OPENERS, PRODUCT_MENTION, TEAM_PREFIX

SIGNATURE_PATTERNS = [
    # "--" separator and everything after it
    r"\s*\n?--+\s.*$",
    # "Sent from my iPhone / Android / mobile"
    r"\s*sent from my (?:iphone|ipad|android|mobile|phone|galaxy)\b.*$",
    # sign-off word followed by a capitalised name at the very end: "Regards, Priya S."
    r"\s*(?i:best regards|kind regards|warm regards|regards|thanks|thank you|cheers|best|sincerely)"
    r"[,!.]?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]*\.?)?\s*$",
]

_SIG_RE = [re.compile(p, flags=re.I | re.S if i < 2 else re.S) for i, p in enumerate(SIGNATURE_PATTERNS)]
_GREETING_RE = re.compile(GREETING)
_TEAM_RE = re.compile(TEAM_PREFIX)
_OPENER_RE = re.compile(r"^(?:" + "|".join(OPENERS) + r")")
_PRODUCT_RE = re.compile(r"\s*" + PRODUCT_MENTION)
_CLOSER_RE = re.compile(r"\s*(?:" + "|".join(CLOSERS) + r")\s*$")
_PLACEHOLDER_RE = re.compile(r"<([a-z_0-9]+)>")


def step_ascii(t: str) -> str:
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii")


def step_pii(t: str) -> str:
    return mask_text(t)


def step_signature(t: str) -> str:
    for rx in _SIG_RE:
        t = rx.sub("", t)
    return t


def step_lowercase(t: str) -> str:
    return _PLACEHOLDER_RE.sub(lambda m: "<" + m.group(1).upper() + ">", t.lower())


def step_greeting(t: str) -> str:
    t = t.strip()
    t = _GREETING_RE.sub("", t)
    return _TEAM_RE.sub("", t)


def step_opener(t: str) -> str:
    return _OPENER_RE.sub("", t)


def step_product(t: str) -> str:
    return _PRODUCT_RE.sub("", t)


def step_closer(t: str) -> str:
    return _CLOSER_RE.sub("", t)


def step_whitespace(t: str) -> str:
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"([!?.,])\1+", r"\1", t)
    return t.strip(" .,;:-")


STEPS = [
    ("ascii", step_ascii, "Convert Unicode to plain ASCII"),
    ("pii", step_pii, "Replace PII with typed placeholders (<EMAIL>, <IPV4>, <PHONE>, <CARD>, <CREDENTIAL>, <URL>)"),
    ("signature", step_signature, "Remove trailing signature / sign-off with a name"),
    ("lowercase", step_lowercase, "Lower-case text, keep placeholders upper-case"),
    ("greeting", step_greeting, "Remove leading greeting"),
    ("opener", step_opener, "Remove stock opener phrase"),
    ("product", step_product, "Remove '(on the <product>)' mention; product is a structured field"),
    ("closer", step_closer, "Remove stock closing sentence"),
    ("whitespace", step_whitespace, "Collapse whitespace and repeated punctuation, trim edge punctuation"),
]


def clean_text(text: str, skip: tuple[str, ...] = ()) -> str:
    """Clean one ticket text. `skip` lets you switch steps off for ablations."""
    if not isinstance(text, str):
        return ""
    for name, fn, _ in STEPS:
        if name not in skip:
            text = fn(text)
    return text


@dataclass
class CleaningLog:
    rows: int = 0
    unique_texts: int = 0
    per_step: list[dict] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.per_step)


def clean_series(s: pd.Series, skip: tuple[str, ...] = ()) -> tuple[pd.Series, pd.DataFrame]:
    """Clean a whole column and count, for each step, how many rows it changed.

    Work is done once per unique text and mapped back, which keeps 1.5M rows fast.
    """
    counts = s.value_counts(dropna=False)
    uniq = pd.Series(counts.index, dtype=object)
    weights = counts.to_numpy()
    current = uniq.fillna("").astype(str)
    log = CleaningLog(rows=int(len(s)), unique_texts=int(len(uniq)))
    for name, fn, desc in STEPS:
        if name in skip:
            log.per_step.append({"step": name, "description": desc, "unique_texts_changed": 0,
                                 "rows_changed": 0, "pct_rows_changed": 0.0, "skipped": True})
            continue
        new = current.map(fn)
        changed = (new != current).to_numpy()
        log.per_step.append({
            "step": name, "description": desc,
            "unique_texts_changed": int(changed.sum()),
            "rows_changed": int(weights[changed].sum()),
            "pct_rows_changed": round(100 * weights[changed].sum() / max(len(s), 1), 2),
            "skipped": False,
        })
        current = new
    mapping = dict(zip(uniq, current))
    cleaned = s.map(mapping)
    empty = (cleaned.str.len() == 0)
    log.per_step.append({"step": "empty_after_cleaning", "description": "Rows left with no text",
                         "unique_texts_changed": int(cleaned[empty].nunique()),
                         "rows_changed": int(empty.sum()),
                         "pct_rows_changed": round(100 * empty.mean(), 2), "skipped": False})
    return cleaned, log.to_frame()


class TextCleaner(BaseEstimator, TransformerMixin):
    """scikit-learn transformer wrapper so cleaning can sit inside a Pipeline."""

    def __init__(self, skip: tuple[str, ...] = ()):
        self.skip = skip

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        s = pd.Series(list(X), dtype=object)
        cleaned, _ = clean_series(s, skip=tuple(self.skip))
        return cleaned.tolist()
