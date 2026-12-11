"""Load the raw ticket export into SQLite as a small star schema.

    python -m src.load_to_sqlite            # builds data/interim/tickets.db

Tables
    dim_category, dim_issue_type, dim_team, dim_priority, dim_product,
    dim_channel, dim_region, dim_agent      lookup tables
    tickets                                 one row per ticket (fact table)

Privacy: customer_name and customer_email never enter the database. The email is
normalised and replaced by a salted hash (customer_key), age is stored as a band and
gender is left out. Free text is passed through the PII masker before loading.
"""
from __future__ import annotations

import sqlite3
import time

import pandas as pd

from src.config import path, set_seed
from src.data_io import load_raw
from src.pii import age_band, hash_id, mask_text, normalise_email

PRIORITY_ORDER = {"Low": 1, "Medium": 2, "High": 3, "Urgent": 4}

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE dim_category  (category_id INTEGER PRIMARY KEY, category_name TEXT UNIQUE NOT NULL);
CREATE TABLE dim_issue_type(issue_type_id TEXT PRIMARY KEY,
                            category_id INTEGER NOT NULL REFERENCES dim_category(category_id));
CREATE TABLE dim_team      (team_id INTEGER PRIMARY KEY, team_name TEXT UNIQUE NOT NULL);
CREATE TABLE dim_priority  (priority_id INTEGER PRIMARY KEY, priority_name TEXT UNIQUE NOT NULL,
                            priority_rank INTEGER NOT NULL, sla_target_hours INTEGER NOT NULL);
CREATE TABLE dim_product   (product_id INTEGER PRIMARY KEY, product_name TEXT UNIQUE NOT NULL);
CREATE TABLE dim_channel   (channel_id INTEGER PRIMARY KEY, channel_name TEXT UNIQUE NOT NULL);
CREATE TABLE dim_region    (region_id INTEGER PRIMARY KEY, region_name TEXT UNIQUE NOT NULL);
CREATE TABLE dim_agent     (agent_code TEXT PRIMARY KEY,
                            team_id INTEGER NOT NULL REFERENCES dim_team(team_id));
CREATE TABLE tickets (
    ticket_id                    INTEGER PRIMARY KEY,
    created_at                   TEXT NOT NULL,
    issue_description            TEXT NOT NULL,
    category_id                  INTEGER NOT NULL REFERENCES dim_category(category_id),
    issue_type_id                TEXT NOT NULL REFERENCES dim_issue_type(issue_type_id),
    product_id                   INTEGER NOT NULL REFERENCES dim_product(product_id),
    channel_id                   INTEGER NOT NULL REFERENCES dim_channel(channel_id),
    region_id                    INTEGER NOT NULL REFERENCES dim_region(region_id),
    declared_language            TEXT,
    customer_key                 TEXT NOT NULL,
    customer_age_band            TEXT,
    subscription_type            TEXT,
    customer_tenure_months       INTEGER,
    previous_tickets             INTEGER,
    customer_segment             TEXT,
    priority_id                  INTEGER NOT NULL REFERENCES dim_priority(priority_id),
    issue_complexity_score       INTEGER,
    team_id                      INTEGER NOT NULL REFERENCES dim_team(team_id),
    assigned_to                  TEXT REFERENCES dim_agent(agent_code),
    status                       TEXT,
    escalated                    TEXT,
    escalation_reason            TEXT,
    reopen_count                 INTEGER,
    first_response_time_hours    REAL,
    resolution_time_hours        REAL,
    paused_hours                 REAL,
    resolution_wallclock_hours   REAL,
    first_resolved_at            TEXT,
    resolved_at                  TEXT,
    closed_at                    TEXT,
    resolved_by                  TEXT,
    resolution_notes             TEXT,
    sla_breached                 TEXT,
    sla_breach_margin            REAL,
    customer_satisfaction_score  REAL
);
"""

INDEXES = """
CREATE INDEX ix_t_created  ON tickets(created_at);
CREATE INDEX ix_t_category ON tickets(category_id);
CREATE INDEX ix_t_team     ON tickets(team_id);
CREATE INDEX ix_t_priority ON tickets(priority_id);
CREATE INDEX ix_t_status   ON tickets(status);
"""


def _dim(values: pd.Series, id_col: str, name_col: str) -> pd.DataFrame:
    names = sorted(values.dropna().astype(str).unique())
    return pd.DataFrame({id_col: range(1, len(names) + 1), name_col: names})


def build(db_path=None) -> None:
    set_seed()
    t0 = time.time()
    df = load_raw(parse_dates=True)
    print(f"read {len(df):,} rows in {time.time() - t0:.0f}s")

    db_path = db_path or path("sqlite_db")
    if db_path.exists():
        db_path.unlink()

    dims = {
        "dim_category": _dim(df["category"], "category_id", "category_name"),
        "dim_team": _dim(df["assigned_team"], "team_id", "team_name"),
        "dim_product": _dim(df["product"], "product_id", "product_name"),
        "dim_channel": _dim(df["channel"], "channel_id", "channel_name"),
        "dim_region": _dim(df["region"], "region_id", "region_name"),
    }
    pr = (df[["priority", "sla_target_hours"]].drop_duplicates().astype({"priority": str})
          .assign(priority_rank=lambda x: x["priority"].map(PRIORITY_ORDER))
          .sort_values("priority_rank").reset_index(drop=True))
    if pr["priority"].duplicated().any():
        raise ValueError("A priority maps to more than one SLA target; check the data.")
    dims["dim_priority"] = pd.DataFrame({
        "priority_id": pr["priority_rank"], "priority_name": pr["priority"],
        "priority_rank": pr["priority_rank"], "sla_target_hours": pr["sla_target_hours"]})

    lk = {name: dict(zip(d.iloc[:, 1], d.iloc[:, 0])) for name, d in dims.items()}

    it = df[["issue_type_id", "category"]].drop_duplicates().astype(str)
    dims["dim_issue_type"] = pd.DataFrame({
        "issue_type_id": it["issue_type_id"],
        "category_id": it["category"].map(lk["dim_category"])})
    ag = df[["assigned_to", "assigned_team"]].drop_duplicates().astype(str)
    dims["dim_agent"] = pd.DataFrame({
        "agent_code": ag["assigned_to"], "team_id": ag["assigned_team"].map(lk["dim_team"])})

    ts = lambda s: s.dt.strftime("%Y-%m-%d %H:%M:%S")  # noqa: E731
    fact = pd.DataFrame({
        "ticket_id": df["ticket_id"],
        "created_at": ts(df["created_at"]),
        "issue_description": pd.Series(df["issue_description"].unique()).pipe(
            lambda u: df["issue_description"].map(dict(zip(u, u.map(mask_text))))),
        "category_id": df["category"].astype(str).map(lk["dim_category"]),
        "issue_type_id": df["issue_type_id"].astype(str),
        "product_id": df["product"].astype(str).map(lk["dim_product"]),
        "channel_id": df["channel"].astype(str).map(lk["dim_channel"]),
        "region_id": df["region"].astype(str).map(lk["dim_region"]),
        "declared_language": df["language"].astype(str),
        "customer_key": hash_id(normalise_email(df["customer_email"])),
        "customer_age_band": age_band(df["customer_age"]).astype(str),
        "subscription_type": df["subscription_type"].astype(str),
        "customer_tenure_months": df["customer_tenure_months"],
        "previous_tickets": df["previous_tickets"],
        "customer_segment": df["customer_segment"].astype(str),
        "priority_id": df["priority"].astype(str).map(lk["dim_priority"]),
        "issue_complexity_score": df["issue_complexity_score"],
        "team_id": df["assigned_team"].astype(str).map(lk["dim_team"]),
        "assigned_to": df["assigned_to"].astype(str),
        "status": df["status"].astype(str),
        "escalated": df["escalated"].astype(object),
        "escalation_reason": df["escalation_reason"].astype(object),
        "reopen_count": df["reopen_count"],
        "first_response_time_hours": df["first_response_time_hours"],
        "resolution_time_hours": df["resolution_time_hours"],
        "paused_hours": df["paused_hours"],
        "resolution_wallclock_hours": df["resolution_wallclock_hours"],
        "first_resolved_at": ts(df["first_resolved_at"]),
        "resolved_at": ts(df["resolved_at"]),
        "closed_at": ts(df["closed_at"]),
        "resolved_by": df["resolved_by"].astype(object),
        "resolution_notes": df["resolution_notes"].astype(object),
        "sla_breached": df["sla_breached"].astype(str),
        "sla_breach_margin": df["sla_breach_margin"],
        "customer_satisfaction_score": df["customer_satisfaction_score"],
    })
    fact = fact.astype(object).where(fact.notna(), None)

    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    order = ["dim_category", "dim_team", "dim_priority", "dim_product", "dim_channel",
             "dim_region", "dim_issue_type", "dim_agent"]
    for name in order:
        dims[name].to_sql(name, con, if_exists="append", index=False)
    cols = list(fact.columns)
    sql = f"INSERT INTO tickets ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
    rows = fact.itertuples(index=False, name=None)
    con.executemany(sql, rows)
    con.executescript(INDEXES)
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    con.execute("ANALYZE")
    con.close()
    print(f"loaded {n:,} tickets into {db_path} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    build()
