"""Quick checks for the Week 1 helpers. Run: python -m pytest -q tests"""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import set_seed  # noqa: E402
from src.pii import age_band, hash_id, mask_text, normalise_email  # noqa: E402
from src.run_sql import split_queries, SQL_FILE  # noqa: E402
from src.text_utils import core_issue, guess_language  # noqa: E402


def test_seed_is_reproducible():
    set_seed(42)
    a = (random.random(), np.random.rand())
    set_seed(42)
    b = (random.random(), np.random.rand())
    assert a == b


def test_core_issue_strips_wrappers():
    t = "Hi there, Been struggling with this. How do I bulk-export data via the API? (on the Mobile App) Thanks in advance."
    assert core_issue(t) == "how do i bulk-export data via the api?"
    t2 = "Team, not sure this is the right place, but i'm hitting rate limits on the api. please advise."
    assert core_issue(t2) == "i'm hitting rate limits on the api"


def test_language_guess():
    assert guess_language("I forgot my password and the reset email never arrives.") == "english"


def test_mask_text():
    out = mask_text("mail a.b@x.com or john at gmail.com from 10.0.0.1, password: hunter2", names={"John"})
    assert "[EMAIL]" in out and "[IPV4]" in out and "[CREDENTIAL]" in out
    assert "a.b@x.com" not in out and "hunter2" not in out and "10.0.0.1" not in out


def test_email_normalise_and_hash():
    e = normalise_email(pd.Series(["Raj.Chen422 at icloud.com", "raj.chen422@icloud.com"]))
    assert e.iloc[0] == e.iloc[1]
    h = hash_id(e)
    assert h.iloc[0] == h.iloc[1] and len(h.iloc[0]) == 16


def test_age_band():
    assert list(age_band(pd.Series([18, 30, 70])).astype(str)) == ["18-24", "25-34", "65+"]


def test_sql_file_has_named_queries():
    q = split_queries(SQL_FILE.read_text(encoding="ascii"))
    assert len(q) == 14 and all(body for _, body in q)
