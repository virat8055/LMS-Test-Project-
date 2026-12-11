"""Text helpers: normalisation, boilerplate stripping and a light language check.

The ticket text follows a pattern of
    [greeting] [opener] <core issue> [(on the <product>)] [closer]
Stripping the greeting, opener, product mention and closer leaves the core issue,
which is what near-duplicate detection and grouped splits are based on.
"""
from __future__ import annotations

import re

import pandas as pd

GREETING = r"^(?:hello|hi there|hi|hey|good morning|good afternoon|dear support|dear team)[,!]?\s+"
TEAM_PREFIX = r"^team,\s+"
OPENERS = [
    r"been struggling with this\.\s*",
    r"hoping you can help:\s*",
    r"i'm having an issue\.\s*",
    r"quick question\s*-\s*",
    r"need some help here\.\s*",
    r"not sure this is the right place, but\s*",
    r"reaching out because\s*",
]
CLOSERS = [
    r"this is fairly urgent for us\.?",
    r"thanks in advance\.?",
    r"any help appreciated\.?",
    r"this started today\.?",
    r"we're a bit stuck\.?",
    r"let me know what you need from me\.?",
    r"please advise\.?",
    r"happy to share more detail\.?",
    r"it's been happening since yesterday\.?",
]
PRODUCT_MENTION = r"\(on the [a-z ]+\)"

_OPENER_RE = re.compile(r"^(?:" + "|".join(OPENERS) + r")")
_CLOSER_RE = re.compile(r"\s*(?:" + "|".join(CLOSERS) + r")\s*$")

# Small stop-word lists for a dependency-free language check.
LANG_STOPWORDS = {
    "english": {"the", "and", "is", "my", "i", "to", "a", "of", "in", "for", "not", "it", "on", "with"},
    "german": {"und", "nicht", "ich", "ist", "das", "mein", "die", "der", "mit", "ein", "auf", "zu"},
    "french": {"le", "les", "je", "pas", "mon", "est", "une", "des", "avec", "pour", "dans", "et"},
    "spanish": {"el", "los", "mi", "por", "que", "una", "con", "para", "es", "del", "las", "y"},
    "portuguese": {"meu", "nao", "voce", "com", "uma", "para", "os", "do", "da", "obrigado", "e"},
}

STOPWORDS_EN = {
    "a", "about", "after", "again", "all", "am", "an", "and", "any", "are", "as", "at", "be",
    "been", "being", "but", "by", "can", "could", "did", "do", "does", "doing", "for", "from",
    "had", "has", "have", "having", "here", "how", "i", "i'm", "if", "in", "into", "is", "it",
    "it's", "its", "just", "me", "more", "my", "need", "no", "not", "of", "on", "or", "our",
    "please", "so", "some", "than", "that", "the", "their", "them", "then", "there", "these",
    "this", "to", "too", "up", "us", "very", "was", "we", "we're", "were", "what", "what's",
    "when", "where", "which", "while", "who", "why", "will", "with", "would", "you", "your",
    "i've", "i'd", "don't", "didn't", "can't", "won't", "isn't",
}


def normalise(s: pd.Series) -> pd.Series:
    """Lower-case, collapse whitespace, strip. Used for exact-duplicate checks."""
    return s.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def core_issue(text: str) -> str:
    """Return the core issue sentence with greeting, opener, product mention and closer removed."""
    t = text.lower().strip()
    t = re.sub(GREETING, "", t)
    t = re.sub(TEAM_PREFIX, "", t)
    t = _OPENER_RE.sub("", t)
    t = re.sub(PRODUCT_MENTION, "", t)
    t = _CLOSER_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip(" .")
    return t


def core_issue_series(s: pd.Series) -> pd.Series:
    """Vectorised core_issue over unique values (fast on 1.5M rows with many repeats)."""
    uniq = pd.Series(s.unique())
    mapping = dict(zip(uniq, uniq.map(core_issue)))
    return s.map(mapping)


def guess_language(text: str) -> str:
    """Very small stop-word vote. Good enough to tell English from the other declared languages."""
    tokens = re.findall(r"[a-z']+", text.lower())
    if not tokens:
        return "unknown"
    scores = {lang: sum(t in words for t in tokens) for lang, words in LANG_STOPWORDS.items()}
    best = max(scores, key=scores.get)
    if any(ord(ch) > 127 for ch in text):
        return "non_ascii"
    return best if scores[best] > 0 else "unknown"


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z][a-z'-]+", text.lower()) if t not in STOPWORDS_EN]
