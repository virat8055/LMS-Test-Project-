"""Build the Week 2 model-ready dataset.

    python -m src.build_dataset

Reads the raw export, keeps only fields that are allowed (no names, e-mails,
age or gender), cleans the text, flags duplicates, assigns the time-based split
and writes:
    data/processed/tickets_week2.pkl      (not in git)
    reports/week2/cleaning_counts.csv     one row per cleaning step
    reports/week2/split_summary.csv       rows per period and split
    reports/week2/duplicate_summary.csv
"""
from __future__ import annotations

import time

import pandas as pd

from src.config import ROOT, path, set_seed
from src.data_io import load_raw
from src.preprocess import clean_series
from src.split import assign_split, split_summary

TARGETS = ["category", "priority", "assigned_team"]
META_COLS = ["product", "channel", "region", "subscription_type", "customer_segment",
             "customer_tenure_months", "previous_tickets"]
# Loaded only for the leakage demonstration in the leakage risk log, never as features.
LEAK_DEMO_COLS = ["issue_type_id", "sla_target_hours", "assigned_to", "issue_complexity_score", "status"]
USECOLS = ["ticket_id", "created_at", "issue_description"] + TARGETS + META_COLS + LEAK_DEMO_COLS

OUT_DIR = ROOT / "reports" / "week2"
PROCESSED = ROOT / "data" / "processed" / "tickets_week2.pkl"


def build() -> pd.DataFrame:
    set_seed()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = load_raw(usecols=USECOLS)
    print(f"loaded {len(df):,} rows, {df.shape[1]} columns ({time.time() - t0:.0f}s)")

    df["clean_text"], log = clean_series(df["issue_description"])
    log.to_csv(OUT_DIR / "cleaning_counts.csv", index=False)
    print(log[["step", "rows_changed", "pct_rows_changed"]].to_string(index=False))

    df = assign_split(df)
    df["hour"] = df["created_at"].dt.hour.astype("int8")
    df["weekday"] = df["created_at"].dt.dayofweek.astype("int8")

    s = split_summary(df)
    s.to_csv(OUT_DIR / "split_summary.csv")
    print(s.to_string())

    dup = pd.DataFrame({
        "measure": [
            "rows", "near-duplicate clusters (normalised raw text)", "rows that repeat an earlier ticket in their cluster",
            "unique cleaned texts", "rows flagged seen_text (excluded from valid/test)",
            "train rows", "train unique cleaned texts", "valid rows", "test rows",
        ],
        "value": [
            len(df), df["cluster_id"].nunique(), int((~df["is_first_in_cluster"]).sum()),
            df["clean_text"].nunique(), int((df["split"] == "seen_text").sum()),
            int((df["split"] == "train").sum()), df.loc[df["split"] == "train", "clean_text"].nunique(),
            int((df["split"] == "valid").sum()), int((df["split"] == "test").sum()),
        ],
    })
    dup.to_csv(OUT_DIR / "duplicate_summary.csv", index=False)
    print(dup.to_string(index=False))

    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(PROCESSED)
    print(f"saved {PROCESSED} ({time.time() - t0:.0f}s)")
    return df


def load_processed() -> pd.DataFrame:
    if not PROCESSED.exists():
        return build()
    return pd.read_pickle(PROCESSED)


if __name__ == "__main__":
    build()
