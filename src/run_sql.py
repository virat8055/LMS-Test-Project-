"""Run every query in sql/week1_queries.sql and save each result as CSV.

    python -m src.run_sql
"""
from __future__ import annotations

import re
import sqlite3
import time

import pandas as pd

from src.config import ROOT, path

SQL_FILE = ROOT / "sql" / "week1_queries.sql"


def split_queries(text: str) -> list[tuple[str, str]]:
    parts = re.split(r"^-- name:\s*(\S+)\s*$", text, flags=re.M)
    # parts = [header, name1, body1, name2, body2, ...]
    return [(parts[i], parts[i + 1].strip()) for i in range(1, len(parts), 2)]


def run_all() -> dict[str, pd.DataFrame]:
    con = sqlite3.connect(path("sqlite_db"))
    out_dir = path("sql_outputs")
    results = {}
    for name, sql in split_queries(SQL_FILE.read_text(encoding="ascii")):
        t0 = time.time()
        df = pd.read_sql_query(sql, con)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        results[name] = df
        print(f"{name}: {len(df)} rows in {time.time() - t0:.1f}s")
    con.close()
    return results


if __name__ == "__main__":
    run_all()
