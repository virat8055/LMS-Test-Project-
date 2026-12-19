"""Time-based hold-out with near-duplicates kept on one side (Week 2).

Rule
    1. Every ticket gets a period from created_at, using the dates in config.yaml:
       train <= 2023-12-31 < valid <= 2024-06-30 < test.
    2. Near-duplicate tickets are grouped into clusters. Two tickets are in the same
       cluster when their text is identical after lower-casing and removing
       punctuation and extra spaces (`cluster_key`).
    3. A cluster belongs to the period of its FIRST ticket. A later ticket whose
       cluster started in an earlier period is flagged `seen_text` and left out of
       validation and test, so no text in valid/test was ever seen in training.

Why the cluster is not the cleaned core issue: after boilerplate removal this
dataset has only 100 core issues, one per issue type. Clusters at that level are
the labels themselves, so keeping them on one side would put every issue type
wholly in train or wholly in test and no model could be trained or tested on it.
This trade-off is recorded in docs/week2/leakage_risk_log.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG

SPLITS = ("train", "valid", "test")


def cluster_key(s: pd.Series) -> pd.Series:
    """Near-duplicate key: lower-case, letters and digits only, single spaces."""
    uniq = pd.Series(s.unique())
    keys = (uniq.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip())
    return s.map(dict(zip(uniq, keys)))


def period_of(ts: pd.Series) -> np.ndarray:
    t_end = pd.Timestamp(CFG["split"]["train_end"])
    v_end = pd.Timestamp(CFG["split"]["valid_end"])
    return np.where(ts <= t_end, "train", np.where(ts <= v_end, "valid", "test"))


def assign_split(df: pd.DataFrame, text_col: str = "issue_description",
                 time_col: str = "created_at") -> pd.DataFrame:
    """Add cluster_id, period, cluster_period, split and dup flags.

    split is one of train / valid / test / seen_text.
    """
    out = df.copy()
    out["cluster_key"] = cluster_key(out[text_col])
    out["cluster_id"] = out["cluster_key"].astype("category").cat.codes.astype("int32")
    out["period"] = period_of(out[time_col])
    first = out.groupby("cluster_id")[time_col].transform("min")
    out["cluster_period"] = period_of(first)
    out["split"] = np.where(out["period"] == out["cluster_period"], out["period"], "seen_text")
    out["cluster_size"] = out.groupby("cluster_id")["cluster_id"].transform("size").astype("int32")
    order = out.sort_values([time_col, "ticket_id"]).groupby("cluster_id").cumcount()
    out["is_first_in_cluster"] = order.reindex(out.index).eq(0)
    out = out.drop(columns="cluster_key")
    return out


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(df["period"], df["split"]).reindex(index=list(SPLITS))
    t["rows_in_period"] = t.sum(axis=1)
    return t
