"""Resolution time prediction (Week 3).

    python -m src.resolution_time

Target   resolution_time_hours, Closed/Resolved tickets only, 0 <= hours <= 720 and
         resolved_at >= created_at (Week 1 cleaning rule).
Features known at ticket creation or triage:
         priority, category, product, channel, region, plan, segment, tenure,
         previous tickets, hour, weekday, month, ticket length (words, characters),
         and a text embedding of the cleaned text.
Text embedding
         If data/week3/text_embeddings_minilm.csv exists (made by src/embed.py with
         Sentence Transformers, e.g. on Colab) it is used. Otherwise a 32-dim LSA
         embedding (TF-IDF + TruncatedSVD, fitted on train) is used.
Skew     The target is modelled as log1p(hours) and predictions are mapped back.
Split    Same dates as Weeks 1-2: train 2022-2023, valid 2024 H1, test 2024 H2.
Metrics  MAE (hours), median absolute error (hours), MAE on log scale, and
         accuracy of buckets: fast <= 1 h, medium 1-8 h, slow > 8 h.
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, median_absolute_error

from src.build_dataset import load_processed
from src.config import ROOT, SEED, set_seed
from src.data_io import load_raw

OUT = ROOT / "reports" / "week3"
FIG = ROOT / "reports" / "figures" / "week3"
MODELS = ROOT / "models"
EMB_FILE = ROOT / "data" / "week3" / "text_embeddings_minilm.csv"

BUCKET_EDGES = (1.0, 8.0)
BUCKET_NAMES = ["fast (<=1h)", "medium (1-8h)", "slow (>8h)"]
CAT_FEATURES = ["priority", "category", "product", "channel", "region",
                "subscription_type", "customer_segment"]
NUM_FEATURES = ["customer_tenure_months", "previous_tickets", "hour", "weekday", "month",
                "n_words", "n_chars"]


def bucket(h) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    return np.where(h <= BUCKET_EDGES[0], 0, np.where(h <= BUCKET_EDGES[1], 1, 2))


def reg_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    bt, bp = bucket(y_true), bucket(y_pred)
    return {
        "mae_hours": round(float(np.mean(np.abs(y_true - y_pred))), 3),
        "median_ae_hours": round(float(median_absolute_error(y_true, y_pred)), 3),
        "mae_log": round(float(np.mean(np.abs(np.log1p(y_true) - np.log1p(y_pred)))), 4),
        "bucket_accuracy": round(float(accuracy_score(bt, bp)), 4),
        "bucket_macro_f1": round(float(f1_score(bt, bp, average="macro")), 4),
    }


def load_resolution_data() -> pd.DataFrame:
    df = load_processed()
    r = load_raw(usecols=["ticket_id", "status", "resolution_time_hours", "resolved_at"],
                 parse_dates=False)
    r["resolved_at"] = pd.to_datetime(r["resolved_at"], errors="coerce")
    df = df.merge(r, on="ticket_id", how="left", suffixes=("", "_raw"))
    st = df["status_raw"] if "status_raw" in df else df["status"]
    keep = (st.astype(str).isin(["Closed", "Resolved"])
            & df["resolution_time_hours"].between(0, 720)
            & (df["resolved_at"] >= df["created_at"]))
    df = df[keep].copy()
    df["month"] = df["created_at"].dt.month.astype("int8")
    df["n_words"] = df["issue_description"].str.split().str.len().astype("int16")
    df["n_chars"] = df["issue_description"].str.len().astype("int16")
    return df


def text_embedding(train_texts: pd.Series, all_texts: pd.Series) -> tuple[pd.DataFrame, str]:
    """Embedding per unique cleaned text. Sentence Transformer file if present, else LSA."""
    uniq = pd.Series(all_texts.unique())
    if EMB_FILE.exists():
        e = pd.read_csv(EMB_FILE).set_index("clean_text")
        missing = set(uniq) - set(e.index)
        if not missing:
            e.columns = [f"emb_{i}" for i in range(e.shape[1])]
            return e.loc[uniq], f"Sentence Transformer ({e.shape[1]} dims, {EMB_FILE.name})"
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(train_texts.unique())
    svd = TruncatedSVD(n_components=32, random_state=SEED).fit(vec.transform(train_texts.unique()))
    E = svd.transform(vec.transform(uniq))
    return pd.DataFrame(E, index=uniq, columns=[f"emb_{i}" for i in range(E.shape[1])]), "LSA (TF-IDF + SVD, 32 dims)"


def design_matrix(d: pd.DataFrame, emb: pd.DataFrame | None, cats: dict) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    for c in CAT_FEATURES:
        X[c] = pd.Categorical(d[c].astype(str), categories=cats[c]).codes
    for c in NUM_FEATURES:
        X[c] = d[c].astype(float)
    if emb is not None:
        X = X.join(pd.DataFrame(emb.loc[d["clean_text"]].to_numpy(), index=d.index, columns=emb.columns))
    return X


def run(save: bool = True) -> dict:
    set_seed()
    for p in (OUT, FIG, MODELS):
        p.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = load_resolution_data()
    tr, va, te = (df[df["period"] == s] for s in ("train", "valid", "test"))
    print(f"rows: train {len(tr):,} valid {len(va):,} test {len(te):,} ({time.time() - t0:.0f}s)")
    ytr = np.log1p(tr["resolution_time_hours"].to_numpy())

    emb, emb_name = text_embedding(tr["clean_text"], df["clean_text"])
    cats = {c: sorted(df[c].astype(str).unique()) for c in CAT_FEATURES}
    cat_mask = [True] * len(CAT_FEATURES) + [False] * (len(NUM_FEATURES) + emb.shape[1])
    cat_mask_noemb = [True] * len(CAT_FEATURES) + [False] * len(NUM_FEATURES)

    rows, preds = [], {}

    def record(name, f_va, f_te, note=""):
        for split, d, p in (("valid", va, f_va), ("test", te, f_te)):
            rows.append({"model": name, "split": split, "rows": len(d), **reg_metrics(d["resolution_time_hours"], p), "note": note})
            if split == "test":
                rows.append({"model": name, "split": "test_unseen_wording", "rows": int((d["split"] == "test").sum()),
                             **reg_metrics(d.loc[d["split"] == "test", "resolution_time_hours"], p[(d["split"] == "test").to_numpy()]), "note": note})
        preds[name] = f_te

    # baselines
    g = tr["resolution_time_hours"].median()
    record("Global median", np.full(len(va), g), np.full(len(te), g))
    mp = tr.groupby("priority", observed=True)["resolution_time_hours"].median()
    record("Median by priority", va["priority"].map(mp).to_numpy(float), te["priority"].map(mp).to_numpy(float))
    mpc = tr.groupby(["priority", "category"], observed=True)["resolution_time_hours"].median()
    f = lambda d: pd.Series(list(zip(d["priority"], d["category"]))).map(mpc).to_numpy(float)  # noqa: E731
    record("Median by priority x category", f(va), f(te))
    mtp = tr.groupby(["clean_text", "priority"], observed=True)["resolution_time_hours"].median()
    f2 = lambda d: pd.Series(list(zip(d["clean_text"], d["priority"]))).map(mtp).fillna(g).to_numpy(float)  # noqa: E731
    record("Median by issue text x priority (lookup)", f2(va), f2(te))

    # Ridge on log target, one-hot + numeric + embedding
    Xtr_full = design_matrix(tr, emb, cats)
    Xva_full, Xte_full = design_matrix(va, emb, cats), design_matrix(te, emb, cats)
    def onehot(X):
        return pd.get_dummies(X, columns=CAT_FEATURES, dtype=float)
    Otr = onehot(Xtr_full); cols = Otr.columns
    mu, sd = Otr.mean(), Otr.std().replace(0, 1)
    Z = lambda X: ((onehot(X).reindex(columns=cols, fill_value=0) - mu) / sd).to_numpy()  # noqa: E731
    ridge = Ridge(alpha=1.0).fit(((Otr - mu) / sd).to_numpy(), ytr)
    record("Ridge (log target)", np.expm1(ridge.predict(Z(Xva_full))), np.expm1(ridge.predict(Z(Xte_full))))

    # Gradient boosting on log target: L2 (geometric mean) and L1 (median)
    importances = {}
    for loss, label in [("squared_error", "L2"), ("absolute_error", "L1")]:
        for use_emb in (False, True):
            cols_used = (CAT_FEATURES + NUM_FEATURES) if not use_emb else list(Xtr_full.columns)
            m = HistGradientBoostingRegressor(loss=loss, max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                              min_samples_leaf=200, categorical_features=(cat_mask if use_emb else cat_mask_noemb),
                                              early_stopping=True, validation_fraction=0.1, random_state=SEED)
            t1 = time.time()
            m.fit(Xtr_full[cols_used], ytr)
            name = f"Gradient boosting {label}, log target, {'with' if use_emb else 'no'} text embedding"
            record(name, np.expm1(m.predict(Xva_full[cols_used])), np.expm1(m.predict(Xte_full[cols_used])),
                   note=f"{m.n_iter_} trees, {time.time() - t1:.0f}s")
            print(name, rows[-2]["mae_hours"], rows[-2]["median_ae_hours"])
            if use_emb and loss == "absolute_error":
                best = m
                if save:
                    joblib.dump({"model": m, "columns": cols_used, "cats": cats, "embedding": emb, "embedding_name": emb_name},
                                MODELS / "resolution_time__hgb_l1.joblib")

    # Ablation: drop priority, or use predicted priority? (priority is set at triage)
    res = pd.DataFrame(rows)
    test_pred = preds["Gradient boosting L1, log target, with text embedding"]
    yt = te["resolution_time_hours"].to_numpy()
    by_pri = pd.DataFrame({"priority": te["priority"].astype(str).to_numpy(), "y": yt, "p": test_pred})
    pri_tab = by_pri.groupby("priority").apply(lambda d: pd.Series(reg_metrics(d["y"], d["p"]) | {"rows": len(d)}),
                                               include_groups=False).reindex(["Low", "Medium", "High", "Urgent"])
    bt, bp = bucket(yt), bucket(test_pred)
    bucket_cm = pd.crosstab(pd.Series(bt).map(dict(enumerate(BUCKET_NAMES))).rename("true"),
                            pd.Series(bp).map(dict(enumerate(BUCKET_NAMES))).rename("predicted")).reindex(
        index=BUCKET_NAMES, columns=BUCKET_NAMES, fill_value=0)

    # permutation-free importance proxy: drop-group ablations on test (cheap, uses fitted best model)
    abl = []
    Xb = Xte_full[best.feature_names_in_].copy()
    base = reg_metrics(yt, np.expm1(best.predict(Xb)))["mae_log"]
    rng = np.random.default_rng(SEED)
    groups = {"priority": ["priority"], "category": ["category"],
              "text embedding": [c for c in Xb.columns if c.startswith("emb_")],
              "ticket length": ["n_words", "n_chars"], "hour/weekday/month": ["hour", "weekday", "month"],
              "customer + channel fields": ["product", "channel", "region", "subscription_type",
                                            "customer_segment", "customer_tenure_months", "previous_tickets"]}
    for gname, gcols in groups.items():
        Xp = Xb.copy()
        perm = rng.permutation(len(Xp))
        Xp[gcols] = Xp[gcols].to_numpy()[perm]
        abl.append({"feature group (shuffled)": gname,
                    "mae_log_increase": round(reg_metrics(yt, np.expm1(best.predict(Xp)))["mae_log"] - base, 4)})
    abl = pd.DataFrame(abl).sort_values("mae_log_increase", ascending=False)

    if save:
        res.to_csv(OUT / "resolution_time_metrics.csv", index=False)
        pri_tab.to_csv(OUT / "resolution_time_by_priority.csv")
        bucket_cm.to_csv(OUT / "resolution_time_bucket_confusion.csv")
        abl.to_csv(OUT / "resolution_time_feature_groups.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        s = by_pri.sample(20000, random_state=SEED)
        axes[0].scatter(np.log1p(s["y"]), np.log1p(s["p"]), s=2, alpha=0.2)
        axes[0].plot([0, 6.6], [0, 6.6], color="grey", lw=1)
        axes[0].set_xlabel("log1p(actual hours)"); axes[0].set_ylabel("log1p(predicted hours)")
        axes[0].set_title("Test: predicted vs actual (20k sample)")
        for p in ["Low", "Medium", "High", "Urgent"]:
            d = by_pri[by_pri.priority == p]
            axes[1].hist(np.log1p(d["y"]), bins=60, histtype="step", density=True, label=p)
        axes[1].set_xlabel("log1p(actual hours)"); axes[1].set_title("Actual resolution time by priority (test)")
        axes[1].legend()
        fig.tight_layout(); fig.savefig(FIG / "resolution_time.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        with open(OUT / "resolution_time_info.json", "w", encoding="ascii") as fh:
            json.dump({"embedding": emb_name, "train_rows": len(tr), "valid_rows": len(va), "test_rows": len(te),
                       "bucket_edges_hours": BUCKET_EDGES, "seconds": round(time.time() - t0)}, fh, indent=2)
    return {"metrics": res, "by_priority": pri_tab, "bucket_cm": bucket_cm, "ablation": abl, "embedding": emb_name}


if __name__ == "__main__":
    out = run()
    pd.set_option("display.width", 220)
    m = out["metrics"]
    print(m[m.split == "test"].to_string(index=False))
    print(out["by_priority"].to_string())
    print(out["bucket_cm"].to_string())
    print(out["ablation"].to_string(index=False))
