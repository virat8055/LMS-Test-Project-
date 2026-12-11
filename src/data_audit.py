"""Week 1 data audit: duplicates, label consistency, PII and field availability.

    python -m src.data_audit      # writes reports/audit/*.csv and audit_summary.json

Nothing here prints or saves raw names or e-mail addresses. Only counts are written.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from src.config import CFG, path, set_seed
from src.data_io import load_raw
from src.pii import scan_text
from src.text_utils import core_issue_series, normalise

GENERALIST = {"Tier 1 Support", "Tier 2 Support"}
SPECIALIST_FOR = {
    "Billing": "Billing", "Refunds": "Billing", "Security": "Security",
    "Bugs & Errors": "Engineering", "Data Sync": "Engineering",
    "Integrations & API": "Engineering", "Performance": "Engineering",
}

# When each field becomes known, relative to the moment a ticket is created.
FIELD_TIMING = {
    "ticket_id": ("at creation", "identifier - never a feature"),
    "created_at": ("at creation", "feature (time of day, weekday, month)"),
    "issue_description": ("at creation", "main text input"),
    "product": ("at creation", "feature"),
    "channel": ("at creation", "feature"),
    "region": ("at creation", "feature"),
    "language": ("at creation", "unreliable - does not match the text; do not use"),
    "customer_name": ("at creation", "PII - drop"),
    "customer_email": ("at creation", "PII - hash to customer_key, never a feature"),
    "customer_age": ("at creation", "personal data - band only, fairness checks only"),
    "customer_gender": ("at creation", "sensitive - exclude from models, fairness checks only"),
    "subscription_type": ("at creation", "feature"),
    "customer_tenure_months": ("at creation", "feature (must be as of creation date)"),
    "previous_tickets": ("at creation", "feature (must count only earlier tickets)"),
    "customer_segment": ("at creation", "feature"),
    "category": ("after triage", "TARGET"),
    "issue_type_id": ("after triage", "fine-grained TARGET / relevance label for similar tickets"),
    "priority": ("after triage", "TARGET"),
    "issue_complexity_score": ("unclear - likely after triage", "exclude until provenance is confirmed"),
    "assigned_team": ("after triage", "TARGET (department)"),
    "assigned_to": ("after triage", "leakage - exclude"),
    "status": ("after creation, changes over time", "leakage - used only to filter rows"),
    "escalated": ("during handling", "leakage - exclude"),
    "escalation_reason": ("during handling", "leakage - exclude"),
    "reopen_count": ("after resolution", "leakage - exclude"),
    "first_response_time_hours": ("during handling", "leakage - exclude"),
    "resolution_time_hours": ("after resolution", "TARGET (resolution time)"),
    "paused_hours": ("during handling", "leakage - exclude"),
    "resolution_wallclock_hours": ("after resolution", "leakage - alternative target only"),
    "first_resolved_at": ("after resolution", "leakage - exclude"),
    "resolved_at": ("after resolution", "leakage - exclude"),
    "closed_at": ("after resolution", "leakage - exclude"),
    "resolved_by": ("after resolution", "leakage - exclude"),
    "resolution_notes": ("after resolution", "TARGET (suggested response)"),
    "sla_target_hours": ("after triage", "leakage - fixed function of priority"),
    "sla_breached": ("after resolution", "leakage - derived from resolution time"),
    "sla_breach_margin": ("after resolution", "leakage - derived from resolution time"),
    "customer_satisfaction_score": ("after closure", "leakage - exclude"),
}


def near_duplicates(texts: pd.Series, labels: pd.Series, n: int = 20000, thr: float = 0.8) -> dict:
    """TF-IDF cosine nearest neighbour on a sample of unique texts."""
    rng = np.random.default_rng(CFG["seed"])
    u = pd.DataFrame({"t": texts, "y": labels}).drop_duplicates("t")
    s = u.iloc[rng.choice(len(u), size=min(n, len(u)), replace=False)].reset_index(drop=True)
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(s["t"])
    nn = NearestNeighbors(n_neighbors=2, metric="cosine").fit(X)
    dist, idx = nn.kneighbors(X)
    sim = 1 - dist[:, 1]
    nb_lab = s["y"].to_numpy()[idx[:, 1]]
    has = sim >= thr
    return {
        "sample_unique_texts": int(len(s)),
        "threshold_cosine": thr,
        "share_with_near_duplicate": round(float(has.mean()), 4),
        "share_near_duplicate_same_issue_type": round(float((nb_lab[has] == s["y"].to_numpy()[has]).mean()), 4),
        "median_nearest_similarity": round(float(np.median(sim)), 4),
    }


def run() -> dict:
    set_seed()
    out = path("audit")
    df = load_raw()
    n = len(df)
    S: dict = {"rows": n, "columns": df.shape[1]}

    # ---------------- duplicates ----------------
    core = core_issue_series(df["issue_description"])
    df["core_issue"] = core
    cols_no_id = [c for c in df.columns if c not in ("ticket_id", "core_issue")]
    S["duplicates"] = {
        "duplicate_ticket_id": int(df["ticket_id"].duplicated().sum()),
        "duplicate_rows_ignoring_id": int(df.duplicated(cols_no_id).sum()),
        "unique_raw_texts": int(df["issue_description"].nunique()),
        "rows_repeating_raw_text": int(df["issue_description"].duplicated().sum()),
        "unique_normalised_texts": int(normalise(df["issue_description"]).nunique()),
        "unique_core_issues": int(core.nunique()),
        "core_issues_per_issue_type_max": int(df.groupby("issue_type_id", observed=True)["core_issue"].nunique().max()),
        "same_customer_same_core_same_day": int(df.assign(d=df["created_at"].dt.date)
                                                .duplicated(["customer_email", "core_issue", "d"]).sum()),
    }
    test_start = pd.Timestamp(CFG["split"]["valid_end"])
    tr_core = set(df.loc[df["created_at"] <= pd.Timestamp(CFG["split"]["train_end"]), "issue_description"])
    te = df.loc[df["created_at"] > test_start, "issue_description"]
    S["duplicates"]["test_rows_whose_exact_text_is_in_train_pct"] = round(100 * te.isin(tr_core).mean(), 2)
    S["near_duplicates"] = near_duplicates(df["issue_description"], df["issue_type_id"].astype(str))

    # ---------------- label consistency ----------------
    g = df.groupby("issue_description", observed=True)
    lab = {}
    for t in ["category", "issue_type_id", "priority", "assigned_team"]:
        k = g[t].nunique()
        lab[f"unique_texts_with_more_than_one_{t}"] = int((k > 1).sum())
        lab[f"rows_in_those_texts_{t}"] = int(g.size()[k > 1].sum())
    lab["issue_types_in_more_than_one_category"] = int(
        (df.groupby("issue_type_id", observed=True)["category"].nunique() > 1).sum())
    for t in ["priority", "assigned_team", "resolution_notes"]:
        ct = pd.crosstab(df["issue_type_id"], df[t])
        lab[f"best_possible_accuracy_{t}_from_issue_type"] = round(float(ct.max(axis=1).sum() / ct.values.sum()), 4)
    spec = df["assigned_team"].astype(str)
    expected = df["category"].astype(str).map(SPECIALIST_FOR)
    outside = ~spec.isin(GENERALIST) & (spec != expected.fillna(""))
    lab["tickets_routed_to_specialist_outside_domain"] = int(outside.sum())
    lab["agent_prefix_disagrees_with_team"] = int(
        (df["assigned_to"].astype(str).str.split("-").str[0].map(
            {"T1": "Tier 1 Support", "T2": "Tier 2 Support", "ENG": "Engineering",
             "BIL": "Billing", "SEC": "Security"}) != spec).sum())
    S["label_consistency"] = lab

    # ---------------- field / rule checks ----------------
    done = df["status"].isin(["Closed", "Resolved"])
    rt = df["resolution_time_hours"]
    chk = {
        "negative_resolution_time": int((rt < 0).sum()),
        "resolution_time_over_720h": int((rt > 720).sum()),
        "resolved_before_created": int((df["resolved_at"] < df["created_at"]).sum()),
        "closed_before_resolved": int((df["closed_at"] < df["resolved_at"]).sum()),
        "first_resolved_after_resolved": int((df["first_resolved_at"] > df["resolved_at"]).sum()),
        "reopened_but_single_resolution": int(((df["reopen_count"] > 0) & df["resolved_at"].notna()
                                               & (df["first_resolved_at"] == df["resolved_at"])).sum()),
        "not_reopened_but_two_resolutions": int(((df["reopen_count"] == 0)
                                                 & (df["first_resolved_at"] != df["resolved_at"])
                                                 & df["resolved_at"].notna()).sum()),
        "first_response_after_resolution": int((df["first_response_time_hours"] > rt).sum()),
        "resolution_time_exceeds_wallclock": int((rt > df["resolution_wallclock_hours"] + 0.01).sum()),
        "csat_on_unresolved_ticket": int((df["customer_satisfaction_score"].notna() & ~done).sum()),
        "sla_flag_vs_time_disagree": int((rt.notna() & ((rt > df["sla_target_hours"]) != (df["sla_breached"] == "Yes"))).sum()),
        "sla_breached_without_resolution": int((rt.isna() & (df["sla_breached"] == "Yes")).sum()),
        "sla_margin_not_target_minus_time": int((rt.notna() & ((df["sla_target_hours"] - rt - df["sla_breach_margin"]).abs() > 0.02)).sum()),
        "priority_to_sla_target_one_to_one": bool(df.groupby("priority", observed=True)["sla_target_hours"].nunique().eq(1).all()),
        "email_written_with_at_instead_of_symbol": int(df["customer_email"].astype(str).str.contains(r"\s+at\s+").sum()),
        "declared_language_not_english_but_text_english_pct": round(100 * float((df["language"] != "English").mean()), 2),
        "non_ascii_text_rows": int(df["issue_description"].str.contains(r"[^\x00-\x7f]").sum()),
    }
    any_bad = ((rt < 0) | (rt > 720) | (df["resolved_at"] < df["created_at"]))
    chk["rows_with_invalid_resolution_time_any"] = int(any_bad.sum())
    chk["resolved_rows"] = int(done.sum())
    S["rule_checks"] = chk

    # ---------------- PII ----------------
    pii_cols = {
        "customer_name": {"type": "direct identifier", "unique": int(df["customer_name"].nunique())},
        "customer_email": {"type": "direct identifier", "unique": int(df["customer_email"].nunique())},
        "customer_age": {"type": "personal attribute", "unique": int(df["customer_age"].nunique())},
        "customer_gender": {"type": "sensitive attribute", "unique": int(df["customer_gender"].nunique())},
        "assigned_to / resolved_by": {"type": "employee identifier (staff code + initial)",
                                      "unique": int(df["assigned_to"].nunique())},
    }
    S["pii_columns"] = pii_cols
    scans = []
    for col in ["issue_description", "resolution_notes"]:
        u = pd.Series(df[col].dropna().unique())
        r = scan_text(u)
        r.insert(0, "column", col)
        scans.append(r)
    names = set(df["customer_name"].unique())
    first = {x.split()[0] for x in names}
    last = {x.split()[-1] for x in names}
    u = pd.Series(df["issue_description"].unique())
    name_rx = r"\b(?:" + "|".join(sorted(first | last)) + r")\b"
    scans.append(pd.DataFrame([{"column": "issue_description", "pattern": "CUSTOMER_NAME_TOKEN",
                                "rows_matched": int(u.str.contains(name_rx, regex=True).sum()),
                                "share": float(u.str.contains(name_rx, regex=True).mean())}]))
    scan = pd.concat(scans, ignore_index=True)
    scan.to_csv(out / "pii_text_scan.csv", index=False)
    S["pii_text_scan_total_hits"] = int(scan["rows_matched"].sum())

    # ---------------- field timing ----------------
    timing = pd.DataFrame([{"field": k, "known": v[0], "use": v[1]} for k, v in FIELD_TIMING.items()])
    timing.to_csv(out / "field_availability.csv", index=False)

    pd.DataFrame([{"check": k, "value": v} for k, v in chk.items()]).to_csv(out / "rule_checks.csv", index=False)
    with open(out / "audit_summary.json", "w", encoding="ascii") as fh:
        json.dump(S, fh, indent=2, default=str)
    return S


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
