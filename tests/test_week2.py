"""Checks for the Week 2 preprocessing pipeline and split. Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import predict_with_threshold, summary_metrics  # noqa: E402
from src.pii import mask_text  # noqa: E402
from src.preprocess import TextCleaner, clean_series, clean_text  # noqa: E402
from src.split import assign_split, cluster_key  # noqa: E402


def test_clean_text_removes_wrappers_and_product():
    t = "Hello, Quick question - Two-factor authentication codes are not being delivered to my phone. (on the Mobile App) This started today."
    assert clean_text(t) == "two-factor authentication codes are not being delivered to my phone"


def test_clean_text_masks_pii_and_signature():
    t = "Dear support, my invoice is wrong. Contact me at Priya.S@corp.com or +91 98765 43210. Regards, Priya S."
    assert clean_text(t) == "my invoice is wrong. contact me at <EMAIL> or <PHONE>"


def test_credential_needs_secret_like_value():
    assert mask_text("Password is right but login failed") == "Password is right but login failed"
    assert mask_text("password: hunter2") == "<CREDENTIAL>"


def test_clean_series_log_counts_rows():
    s = pd.Series(["Hi, I want to close my account. Please advise."] * 3 + ["how do i add another admin?"])
    cleaned, log = clean_series(s)
    assert cleaned.tolist()[0] == "i want to close my account"
    greet = log.set_index("step").loc["greeting", "rows_changed"]
    assert greet == 3


def test_text_cleaner_is_sklearn_compatible():
    out = TextCleaner().fit_transform(["Hey, Thanks in advance.", "Hi, API is slow"])
    assert out == ["", "api is slow"]


def test_cluster_key_ignores_case_and_punctuation():
    k = cluster_key(pd.Series(["Hi, My App crashes!", "hi my app   crashes"]))
    assert k.iloc[0] == k.iloc[1]


def test_split_keeps_clusters_on_one_side():
    df = pd.DataFrame({
        "ticket_id": [1, 2, 3, 4],
        "issue_description": ["same text", "Same text!", "new text", "other"],
        "created_at": pd.to_datetime(["2023-05-01", "2024-09-01", "2024-09-02", "2024-03-01"]),
    })
    out = assign_split(df).set_index("ticket_id")["split"]
    assert out[1] == "train" and out[2] == "seen_text" and out[3] == "test" and out[4] == "valid"


def test_threshold_prediction():
    proba = np.array([[0.7, 0.3], [0.9, 0.1]])
    classes = np.array(["A", "B"])
    assert list(predict_with_threshold(proba, classes, "B", 0.25)) == ["B", "A"]


def test_priority_metrics_under_prioritisation():
    m = summary_metrics("priority", ["Urgent", "Low"], ["Low", "Low"])
    assert m["urgent_recall"] == 0.0 and m["under_prioritised_pct"] == 50.0
