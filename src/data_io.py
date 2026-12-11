"""Read the raw ticket export with consistent types."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import raw_data_path

DATE_COLS = ["created_at", "first_resolved_at", "resolved_at", "closed_at"]

CATEGORY_COLS = [
    "category", "issue_type_id", "product", "channel", "region", "language",
    "customer_gender", "subscription_type", "customer_segment", "priority",
    "assigned_team", "assigned_to", "status", "escalated", "escalation_reason",
    "resolved_by", "resolution_notes", "sla_breached",
]


def load_raw(path: str | Path | None = None, usecols: list[str] | None = None,
             parse_dates: bool = True) -> pd.DataFrame:
    """Load the ticket export. Compression (.bz2) is detected from the file name."""
    p = Path(path) if path else raw_data_path()
    compression = "bz2" if p.suffix == ".bz2" else None
    df = pd.read_csv(p, usecols=usecols, compression=compression, low_memory=False)
    if parse_dates:
        for c in DATE_COLS:
            if c in df.columns:
                df[c] = pd.to_datetime(df[c], errors="coerce")
    for c in CATEGORY_COLS:
        if c in df.columns:
            df[c] = df[c].astype("category")
    return df
