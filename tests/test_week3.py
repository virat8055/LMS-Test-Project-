"""Checks for Week 3 helpers (no GPU or transformer libraries needed). Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.confidence import choose_threshold, sweep  # noqa: E402
from src.resolution_time import bucket, reg_metrics  # noqa: E402
from src.transformer_models import COUNTS, TfidfLR, class_weights, expand, load_counts, train_rows  # noqa: E402


def test_buckets():
    assert list(bucket([0.5, 1.0, 1.01, 8.0, 9.0])) == [0, 0, 1, 1, 2]


def test_reg_metrics():
    m = reg_metrics([1, 2, 10], [1, 4, 10])
    assert m["mae_hours"] == round(2 / 3, 3) and m["median_ae_hours"] == 0.0
    assert m["bucket_accuracy"] == 1.0


def test_negative_predictions_clipped():
    assert reg_metrics([1.0], [-5.0])["mae_hours"] == 1.0


def test_sweep_and_threshold():
    y = np.array(["A", "A", "B", "B"], dtype=object)
    P = np.array([[0.9, 0.1], [0.6, 0.4], [0.45, 0.55], [0.7, 0.3]])
    s = sweep(y, P, np.array(["A", "B"]))
    row = s[s.threshold == 0.8].iloc[0]
    assert row.auto_share == 0.25 and row.auto_accuracy == 1.0
    assert row.errors_caught_share == 1.0  # the only error (last row, conf 0.7) goes to manual
    assert choose_threshold(s, 0.99) == 0.71


def test_class_weights_balanced():
    w = class_weights(pd.Series(["a", "b"]), np.array([30, 10]))
    assert abs(w["a"] * 30 - w["b"] * 10) < 1e-9


def test_counts_file_reproduces_week2_split():
    if not COUNTS.exists():
        return
    c = load_counts()
    assert c.groupby("split")["n"].sum().to_dict() == {"test": 30169, "train": 878376, "valid": 41508}
    assert set(c.columns) == {"split", "clean_text", "category", "priority", "assigned_team", "n"}


def test_tfidf_on_counts_matches_week2_category():
    if not COUNTS.exists():
        return
    c = load_counts()
    m = TfidfLR().fit(*train_rows(c, "category"))
    tt, ty = expand(c, "test", "category")
    u = pd.Series(tt).unique()
    pred = m.classes_[m.predict_proba(list(u)).argmax(1)]
    acc = (pd.Series(tt).map(dict(zip(u, pred))).to_numpy() == ty).mean()
    assert acc == 1.0
